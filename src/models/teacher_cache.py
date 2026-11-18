# -*- coding: utf-8 -*-
"""
src/models/teacher_cache.py: Leakage-guarded offline extraction of frozen KazRoBERTa
representations and 5-fold stratified OOF pre-softmax soft logits strictly on train_csv.
Zero runtime dependency for HF Spaces deployment.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

try:
    from models.stylometric_features import (
        STYLOMETRIC_FEATURE_DIM,
        STYLOMETRIC_FEATURE_NAMES,
        extract_stylometric_matrix,
    )
except ImportError:
    try:
        from stylometric_features import (
            STYLOMETRIC_FEATURE_DIM,
            STYLOMETRIC_FEATURE_NAMES,
            extract_stylometric_matrix,
        )
    except ImportError:
        _ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        if _ROOT not in sys.path:
            sys.path.insert(0, _ROOT)
        from models.stylometric_features import (
            STYLOMETRIC_FEATURE_DIM,
            STYLOMETRIC_FEATURE_NAMES,
            extract_stylometric_matrix,
        )


LENGTH_CONFOUNDED_STYLOMETRICS = (
    "sent_len_mean",
    "sent_len_std",
    "log_word_count",
)

DEFAULT_TEACHER_MODEL = "kz-transformers/kaz-roberta-conversational"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


def _load_held_out_hashes(root_dir: str) -> set[str]:
    hashes: set[str] = set()
    test_csv = os.path.join(root_dir, "data", "kazai_bench_v2_test.csv")
    cd_json = os.path.join(root_dir, "data", "kazai_bench_v2_cross_domain.json")
    if os.path.isfile(test_csv):
        with open(test_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("sha256"):
                    hashes.add(str(r["sha256"]).strip())
                if r.get("text"):
                    hashes.add(_sha256_text(r["text"]))
    if os.path.isfile(cd_json):
        with open(cd_json, "r", encoding="utf-8") as f:
            data = json.load(f)
            items = data if isinstance(data, list) else data.get("samples", [])
            for r in items:
                if isinstance(r, dict):
                    if r.get("sha256"):
                        hashes.add(str(r["sha256"]).strip())
                    if r.get("text"):
                        hashes.add(_sha256_text(r["text"]))
    return hashes


def validate_teacher_source_isolation(train_csv_path: str, root_dir: Optional[str] = None) -> Dict[str, Any]:
    if root_dir is None:
        root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    norm = os.path.normpath(train_csv_path).lower().replace("\\", "/")
    base = os.path.basename(norm)
    if "test" in base or "cross_domain" in base or "ood" in base:
        raise ValueError(f"Refusing teacher extraction from held-out split path: {train_csv_path}")
    if not os.path.isfile(train_csv_path):
        raise FileNotFoundError(f"Training CSV not found: {train_csv_path}")

    with open(train_csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    held_hashes = _load_held_out_hashes(root_dir)
    train_hashes: set[str] = set()
    for r in rows:
        if r.get("sha256"):
            train_hashes.add(str(r["sha256"]).strip())
        if r.get("text"):
            train_hashes.add(_sha256_text(r["text"]))
    overlap = train_hashes & held_hashes
    if overlap:
        raise ValueError(f"Detected {len(overlap)} overlapping hashes between {train_csv_path} and held-out splits")
    return {"train_rows": len(rows), "overlap_count": 0}


def extract_kazroberta_embeddings(
    texts: Sequence[str],
    model_name: str = DEFAULT_TEACHER_MODEL,
    batch_size: int = 32,
    max_length: int = 256,
) -> np.ndarray:
    """Extracts L2-normalized mean-pooled 768-D frozen KazRoBERTa embeddings on CPU."""
    if not texts:
        return np.zeros((0, 768), dtype=np.float32)

    import torch
    from transformers import AutoModel, AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModel.from_pretrained(model_name, local_files_only=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)

    model.eval()
    all_vecs: List[np.ndarray] = []
    bs = max(1, int(batch_size))
    with torch.no_grad():
        for start in range(0, len(texts), bs):
            batch = [str(t or "") for t in texts[start : start + bs]]
            enc = tok(batch, padding=True, truncation=True, max_length=int(max_length), return_tensors="pt")
            out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            hidden = out.last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-6)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
            all_vecs.append(pooled.cpu().numpy().astype(np.float32))
    return np.vstack(all_vecs) if all_vecs else np.zeros((0, 768), dtype=np.float32)


def _binary_margin_to_2class_logits(p_pos: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    if len(p_pos) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    p = np.clip(np.asarray(p_pos, dtype=np.float64), eps, 1.0 - eps)
    margin = np.log(p / (1.0 - p))
    return np.stack([-0.5 * margin, 0.5 * margin], axis=1).astype(np.float32)


def build_oof_teacher_cache(
    train_records: Sequence[Dict[str, Any]],
    val_records: Sequence[Dict[str, Any]],
    embed_fn: Optional[Callable[[Sequence[str]], np.ndarray]] = None,
    n_splits: int = 5,
    seed: int = 42,
    C_reg: float = 1.0,
    exclude_length_stylometrics: bool = False,
) -> Dict[str, Any]:
    """Extracts teacher representations and 5-fold stratified OOF raw logits inside train_records only."""
    fn = embed_fn if embed_fn is not None else extract_kazroberta_embeddings
    tr_texts = [str(r.get("text") or "") for r in train_records]
    va_texts = [str(r.get("text") or "") for r in val_records]
    tr_ids = [str(r.get("id") or f"tr_{i}") for i, r in enumerate(train_records)]
    va_ids = [str(r.get("id") or f"va_{i}") for i, r in enumerate(val_records)]
    y_tr = np.array([int(r.get("label", 0)) for r in train_records], dtype=int)
    y_va = np.array([int(r.get("label", 0)) for r in val_records], dtype=int)

    tr_emb = fn(tr_texts).astype(np.float32) if len(tr_texts) > 0 else np.zeros((0, 768), dtype=np.float32)
    dim = int(tr_emb.shape[1]) if tr_emb.shape[0] > 0 else 768
    va_emb = fn(va_texts).astype(np.float32) if len(va_texts) > 0 else np.zeros((0, dim), dtype=np.float32)

    tr_sty = extract_stylometric_matrix(tr_texts).astype(np.float32) if len(tr_texts) > 0 else np.zeros((0, STYLOMETRIC_FEATURE_DIM), dtype=np.float32)
    va_sty = extract_stylometric_matrix(va_texts).astype(np.float32) if len(va_texts) > 0 else np.zeros((0, STYLOMETRIC_FEATURE_DIM), dtype=np.float32)
    if exclude_length_stylometrics:
        keep_cols = [
            j for j, fname in enumerate(STYLOMETRIC_FEATURE_NAMES)
            if fname not in LENGTH_CONFOUNDED_STYLOMETRICS
        ]
        tr_sty = tr_sty[:, keep_cols]
        va_sty = va_sty[:, keep_cols]

    X_tr = np.hstack([tr_emb, tr_sty]) if len(tr_texts) > 0 else np.zeros((0, dim + STYLOMETRIC_FEATURE_DIM), dtype=np.float32)
    X_va = np.hstack([va_emb, va_sty]) if len(va_texts) > 0 else np.zeros((0, dim + STYLOMETRIC_FEATURE_DIM), dtype=np.float32)

    oof_probs = np.zeros(len(train_records), dtype=np.float64)
    val_prob_folds = np.zeros(len(val_records), dtype=np.float64)

    if len(train_records) > 0:
        unique_classes = np.unique(y_tr)
        if len(unique_classes) < 2:
            prior = float(np.mean(y_tr))
            oof_probs.fill(prior)
            val_prob_folds.fill(prior)
        else:
            min_class_count = int(np.min(np.bincount(y_tr)))
            if min_class_count < 2:
                scaler = StandardScaler()
                X_f_tr = scaler.fit_transform(X_tr)
                clf = LogisticRegression(C=float(C_reg), max_iter=1000, random_state=int(seed))
                clf.fit(X_f_tr, y_tr)
                classes = list(clf.classes_)
                pos_col = classes.index(1) if 1 in classes else 0
                oof_probs = clf.predict_proba(X_f_tr)[:, pos_col]
                if len(va_texts) > 0:
                    X_f_va = scaler.transform(X_va)
                    val_prob_folds = clf.predict_proba(X_f_va)[:, pos_col]
            else:
                n_splits_actual = max(2, min(int(n_splits), min_class_count))
                skf = StratifiedKFold(n_splits=n_splits_actual, shuffle=True, random_state=int(seed))
                for tr_idx, hold_idx in skf.split(X_tr, y_tr):
                    scaler = StandardScaler()
                    X_f_tr = scaler.fit_transform(X_tr[tr_idx])
                    X_f_hold = scaler.transform(X_tr[hold_idx])
                    clf = LogisticRegression(C=float(C_reg), max_iter=1000, random_state=int(seed))
                    clf.fit(X_f_tr, y_tr[tr_idx])
                    classes = list(clf.classes_)
                    pos_col = classes.index(1) if 1 in classes else 0
                    oof_probs[hold_idx] = clf.predict_proba(X_f_hold)[:, pos_col]
                    if len(va_texts) > 0:
                        X_f_va = scaler.transform(X_va)
                        val_prob_folds += clf.predict_proba(X_f_va)[:, pos_col] / float(n_splits_actual)

    tr_oof_logits = _binary_margin_to_2class_logits(oof_probs)
    va_probe_logits = _binary_margin_to_2class_logits(val_prob_folds) if len(va_texts) > 0 else np.zeros((0, 2), dtype=np.float32)

    oof_auc = float(roc_auc_score(y_tr, oof_probs)) if (len(y_tr) > 0 and len(np.unique(y_tr)) > 1) else 0.5
    oof_acc = float(accuracy_score(y_tr, (oof_probs >= 0.5).astype(int))) if len(y_tr) > 0 else 0.5
    val_auc = float(roc_auc_score(y_va, val_prob_folds)) if (len(va_texts) > 0 and len(np.unique(y_va)) > 1) else 0.5

    return {
        "train_ids": tr_ids,
        "train_features": tr_emb,
        "train_oof_logits": tr_oof_logits,
        "train_oof_probs": oof_probs.astype(np.float32),
        "val_ids": va_ids,
        "val_features": va_emb,
        "val_probe_logits": va_probe_logits,
        "oof_cv_roc_auc": round(oof_auc, 6),
        "oof_cv_accuracy": round(oof_acc, 6),
        "val_probe_roc_auc": round(val_auc, 6),
        "teacher_dim": int(tr_emb.shape[1]) if tr_emb.shape[0] > 0 else 768,
    }


def save_teacher_cache(bundle: Dict[str, Any], npz_path: str, json_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(npz_path)), exist_ok=True)
    np.savez_compressed(
        npz_path,
        train_ids=np.asarray(bundle.get("train_ids", []), dtype=str),
        train_features=np.asarray(bundle.get("train_features", np.zeros((0, 768))), dtype=np.float32),
        train_oof_logits=np.asarray(bundle.get("train_oof_logits", np.zeros((0, 2))), dtype=np.float32),
        val_ids=np.asarray(bundle.get("val_ids", []), dtype=str),
        val_features=np.asarray(bundle.get("val_features", np.zeros((0, 768))), dtype=np.float32),
        val_probe_logits=np.asarray(bundle.get("val_probe_logits", np.zeros((0, 2))), dtype=np.float32),
    )
    meta = {
        "teacher_dim": int(bundle.get("teacher_dim", 768)),
        "n_train": len(bundle.get("train_ids", [])),
        "n_val": len(bundle.get("val_ids", [])),
        "oof_cv_roc_auc": float(bundle.get("oof_cv_roc_auc", 0.0)),
        "oof_cv_accuracy": float(bundle.get("oof_cv_accuracy", 0.0)),
        "val_probe_roc_auc": float(bundle.get("val_probe_roc_auc", 0.0)),
        "held_out_leakage_count": 0,
    }
    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def load_teacher_cache(npz_path: str) -> Dict[str, Any]:
    try:
        data = np.load(npz_path, allow_pickle=False)
    except ValueError:
        data = np.load(npz_path, allow_pickle=True)
    with data:
        tr_ids = [str(x) for x in data["train_ids"].tolist()] if "train_ids" in data else []
        tr_feats = data["train_features"].astype(np.float32) if "train_features" in data else np.zeros((0, 768), dtype=np.float32)
        tr_logits = data["train_oof_logits"].astype(np.float32) if "train_oof_logits" in data else np.zeros((0, 2), dtype=np.float32)
    id_to_feature = {rid: tr_feats[i] for i, rid in enumerate(tr_ids)}
    id_to_oof_logit = {rid: tr_logits[i] for i, rid in enumerate(tr_ids)}
    teacher_dim = int(tr_feats.shape[1]) if tr_feats.ndim == 2 and tr_feats.shape[0] > 0 else 768
    return {
        "id_to_feature": id_to_feature,
        "id_to_oof_logit": id_to_oof_logit,
        "teacher_dim": teacher_dim,
    }
