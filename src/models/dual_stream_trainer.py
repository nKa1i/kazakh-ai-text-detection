# -*- coding: utf-8 -*-
"""
src/models/dual_stream_trainer.py: Stratified train/validation splitting,
dual-stream neural training with Youden's J calibration, model evaluation,
and Kaggle Dual Tesla T4 5-stage KazRoBERTa ablation kernel generation.
"""

from __future__ import annotations

import ast
import base64
import copy
import csv
import json
import math
import os
import random
import sys
import zlib
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    torch = None
    nn = None
    F = None
    HAS_TORCH = False

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from api.morpheme_tokenizer import MorphemeTokenizer
from models.morpho_contrastive_detector import (
    MorphoContrastiveDetector,
    MorphemeEncoder,
    build_dual_stream_detector_from_config,
)
from src.models.contextual_backbone import ContextualSemanticBackbone
from src.models.kazakh_tokenizer import DeterministicKazakhTokenizer


def stratified_train_val_split(
    records: List[Dict[str, Any]],
    val_ratio: float = 0.10,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Splits records into stratified train and validation partitions.
    Preserves genre and 50/50 class balance (label 0 vs label 1) per genre.

    Ensures that for each genre, k_val samples of class 0 and k_val samples of class 1
    are allocated to the validation split (clamped so train retains at least 1 sample
    of each label when available). On kazai_bench_v2_train.csv (N=1600), produces
    exactly 1,440 train and 160 validation records.
    """
    if not records:
        return [], []
    if val_ratio <= 0.0:
        return list(records), []
    if val_ratio >= 1.0:
        return [], list(records)

    genres: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        g = str(r.get("domain") or r.get("genre") or "unknown")
        genres.setdefault(g, []).append(r)

    rng = random.Random(seed)
    train_records: List[Dict[str, Any]] = []
    val_records: List[Dict[str, Any]] = []

    for g in sorted(genres.keys()):
        # Stably sort by record ID before shuffling for absolute reproducibility
        items = sorted(genres[g], key=lambda x: str(x.get("id", "")))
        h_bucket = [r for r in items if int(r.get("label", 0)) == 0]
        a_bucket = [r for r in items if int(r.get("label", 0)) == 1]
        rng.shuffle(h_bucket)
        rng.shuffle(a_bucket)

        n_pairs = min(len(h_bucket), len(a_bucket))
        if n_pairs > 0:
            k_val = int(round(n_pairs * val_ratio))
            if val_ratio > 0.0 and n_pairs > 1:
                k_val = max(1, k_val)
            # Ensure train retains at least 1 sample of each label when available
            max_val = min(max(0, len(h_bucket) - 1), max(0, len(a_bucket) - 1))
            k_val = min(k_val, max_val)

            val_records.extend(h_bucket[:k_val])
            val_records.extend(a_bucket[:k_val])
            train_records.extend(h_bucket[k_val:n_pairs])
            train_records.extend(a_bucket[k_val:n_pairs])

        excess_h = h_bucket[n_pairs:]
        excess_a = a_bucket[n_pairs:]
        for excess in [excess_h, excess_a]:
            if excess:
                k_excess = int(round(len(excess) * val_ratio))
                val_records.extend(excess[:k_excess])
                train_records.extend(excess[k_excess:])

    return train_records, val_records


def calibrate_youden_threshold(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    min_th: float = 0.25,
    max_th: float = 0.75,
) -> float:
    """
    Computes Youden's J statistic (Sensitivity + Specificity - 1) on validation scores
    and selects the optimal decision threshold clamped strictly to [min_th, max_th].
    """
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return 0.50

    candidates = np.linspace(min_th, max_th, 101)
    best_j = -1e9
    best_th = 0.50

    for th in candidates:
        preds = (y_scores >= th).astype(int)
        tp = np.sum((preds == 1) & (y_true == 1))
        fn = np.sum((preds == 0) & (y_true == 1))
        tn = np.sum((preds == 0) & (y_true == 0))
        fp = np.sum((preds == 1) & (y_true == 0))
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        j = tpr - fpr
        if j > best_j:
            best_j = j
            best_th = float(th)

    return float(np.clip(best_th, min_th, max_th))


def compute_inverse_sqrt_genre_weights(records: List[Dict[str, Any]]) -> np.ndarray:
    """
    Computes per-sample inverse-square-root genre/class cell weights normalized to mean 1.0.
    Calculates cell counts (domain/genre, label) strictly across the provided training records.
    """
    if not records:
        return np.empty((0,), dtype=np.float32)

    cell_counts: Dict[Tuple[str, int], int] = {}
    for r in records:
        g = str(r.get("domain") or r.get("genre") or "unknown")
        l = int(r.get("label", 0))
        key = (g, l)
        cell_counts[key] = cell_counts.get(key, 0) + 1

    raw_weights = []
    for r in records:
        g = str(r.get("domain") or r.get("genre") or "unknown")
        l = int(r.get("label", 0))
        cnt = cell_counts.get((g, l), 1)
        w = 1.0 / math.sqrt(max(1, cnt))
        raw_weights.append(w)

    weights = np.asarray(raw_weights, dtype=np.float32)
    mean_w = float(np.mean(weights))
    if mean_w > 1e-12:
        weights = weights / mean_w
    return weights


def evaluate_detector_on_split(
    model: Any,
    tokenizer: DeterministicKazakhTokenizer,
    morpheme_tokenizer: Any,
    records: List[Dict[str, Any]],
    threshold: float = 0.5,
    max_seq_len: int = 128,
    ling_feat_mean: Optional[Sequence[float]] = None,
    ling_feat_std: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """
    Evaluates MorphoContrastiveDetector on a split and computes classification,
    EER, calibration, gate activation, and per-genre metrics.
    """
    threshold = float(threshold)
    n_samples = len(records)
    if n_samples == 0:
        return {
            "n_samples": 0,
            "roc_auc": 0.5,
            "eer": 0.5,
            "calibrated_threshold": threshold,
            "accuracy_calibrated": 0.0,
            "f1_calibrated": 0.0,
            "macro_f1": 0.0,
            "fpr_calibrated": 0.0,
            "fnr_calibrated": 0.0,
            "accuracy_05": 0.0,
            "f1_05": 0.0,
            "gate_mean": 0.5,
            "gate_std": 0.0,
            "per_genre": {},
            "probabilities": [],
        }

    device = (
        next(model.parameters()).device
        if hasattr(model, "parameters") and list(model.parameters())
        else torch.device("cpu")
    )
    model.eval()

    all_probs: List[float] = []
    all_gates: List[np.ndarray] = []
    batch_size = 64

    ling_dim = getattr(model, "ling_feat_dim", 0)
    if ling_dim == 0 and hasattr(model, "base_model"):
        ling_dim = getattr(model.base_model, "ling_feat_dim", 0)

    with torch.no_grad():
        for i in range(0, n_samples, batch_size):
            chunk = records[i : i + batch_size]
            texts = [str(r.get("text") or "") for r in chunk]

            tok_res = tokenizer(texts, max_length=max_seq_len, return_tensors="pt")
            input_ids = tok_res["input_ids"].to(device)
            attention_mask = tok_res["attention_mask"].to(device)

            morph_batch = morpheme_tokenizer.batch_encode(texts, max_length=max_seq_len)
            if not isinstance(morph_batch, torch.Tensor):
                morph_ids = torch.tensor(morph_batch, dtype=torch.long, device=device)
            else:
                morph_ids = morph_batch.to(device)

            kwargs: Dict[str, Any] = {}
            if ling_dim > 0:
                from models.stylometric_features import extract_stylometric_matrix
                fst_overlay = getattr(morpheme_tokenizer, "fst", None)
                ling_mat = extract_stylometric_matrix(
                    texts,
                    fst_overlay=fst_overlay,
                    mean=ling_feat_mean,
                    std=ling_feat_std,
                )
                kwargs["ling_feats"] = torch.tensor(ling_mat, dtype=torch.float32, device=device)

            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                morpheme_ids=morph_ids,
                **kwargs,
            )
            logits = out["logits"]
            probs = F.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
            all_probs.extend(probs.tolist())

            if "gate" in out and out["gate"] is not None:
                gate_np = out["gate"].detach().cpu().numpy()
                all_gates.append(gate_np)

    if all_gates:
        gates_arr = np.concatenate(all_gates, axis=0)
        gate_mean = float(np.mean(gates_arr))
        gate_std = float(np.std(gates_arr))
    else:
        gate_mean = 0.5
        gate_std = 0.0

    has_labels = all("label" in r and r["label"] is not None for r in records)
    if has_labels:
        y_true = np.array([int(r["label"]) for r in records], dtype=int)
        y_scores = np.array(all_probs, dtype=float)

        if len(np.unique(y_true)) > 1:
            roc_auc = float(roc_auc_score(y_true, y_scores))
            fpr_arr, tpr_arr, _ = roc_curve(y_true, y_scores)
            fnr_arr = 1.0 - tpr_arr
            eer_idx = int(np.nanargmin(np.abs(fnr_arr - fpr_arr)))
            eer = float((fpr_arr[eer_idx] + fnr_arr[eer_idx]) / 2.0)
        else:
            roc_auc = 0.5
            eer = 0.5

        preds_cal = (y_scores >= threshold).astype(int)
        tp = int(np.sum((preds_cal == 1) & (y_true == 1)))
        fn = int(np.sum((preds_cal == 0) & (y_true == 1)))
        tn = int(np.sum((preds_cal == 0) & (y_true == 0)))
        fp = int(np.sum((preds_cal == 1) & (y_true == 0)))

        accuracy_calibrated = float((tp + tn) / len(y_true)) if len(y_true) > 0 else 0.0
        f1_calibrated = float(f1_score(y_true, preds_cal, zero_division=0))
        macro_f1 = float(f1_score(y_true, preds_cal, average="macro", zero_division=0))
        fpr_calibrated = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        fnr_calibrated = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

        preds_05 = (y_scores >= 0.5).astype(int)
        accuracy_05 = float(accuracy_score(y_true, preds_05))
        f1_05 = float(f1_score(y_true, preds_05, zero_division=0))

        per_genre: Dict[str, Dict[str, Any]] = {}
        genre_groups: Dict[str, List[int]] = {}
        for idx, r in enumerate(records):
            g = str(r.get("domain") or r.get("genre") or "unknown")
            genre_groups.setdefault(g, []).append(idx)

        for g, indices in sorted(genre_groups.items()):
            g_y_true = y_true[indices]
            g_y_scores = y_scores[indices]
            g_preds_cal = preds_cal[indices]
            g_preds_05 = preds_05[indices]

            if len(np.unique(g_y_true)) > 1:
                g_roc = float(roc_auc_score(g_y_true, g_y_scores))
            else:
                g_roc = 0.5

            per_genre[g] = {
                "n_samples": len(indices),
                "roc_auc": g_roc,
                "accuracy_calibrated": float(accuracy_score(g_y_true, g_preds_cal)),
                "f1_calibrated": float(f1_score(g_y_true, g_preds_cal, zero_division=0)),
                "accuracy_05": float(accuracy_score(g_y_true, g_preds_05)),
                "f1_05": float(f1_score(g_y_true, g_preds_05, zero_division=0)),
            }
    else:
        roc_auc = 0.5
        eer = 0.5
        accuracy_calibrated = 0.0
        f1_calibrated = 0.0
        macro_f1 = 0.0
        fpr_calibrated = 0.0
        fnr_calibrated = 0.0
        accuracy_05 = 0.0
        f1_05 = 0.0
        per_genre = {}

    return {
        "n_samples": n_samples,
        "roc_auc": roc_auc,
        "eer": eer,
        "calibrated_threshold": threshold,
        "accuracy_calibrated": accuracy_calibrated,
        "f1_calibrated": f1_calibrated,
        "macro_f1": macro_f1,
        "fpr_calibrated": fpr_calibrated,
        "fnr_calibrated": fnr_calibrated,
        "accuracy_05": accuracy_05,
        "f1_05": f1_05,
        "gate_mean": gate_mean,
        "gate_std": gate_std,
        "per_genre": per_genre,
        "probabilities": all_probs,
    }


def train_dual_stream_detector(
    train_records: List[Dict[str, Any]],
    val_records: List[Dict[str, Any]],
    vocab_size: int = 8192,
    embed_dim: int = 128,
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 3e-3,
    lambda_supcon: float = 0.3,
    max_seq_len: int = 128,
    seed: int = 42,
    teacher_probs: Optional[Dict[str, float]] = None,
    alpha_kd: float = 0.4,
    temperature_kd: float = 2.0,
    tokenizer_mode: str = "v1",
    backbone_type: str = "v1",
    num_transformer_layers: int = 0,
    nhead: int = 4,
    use_multiscale_conv: bool = False,
    use_stylometric_features: bool = False,
    use_genre_balance: bool = False,
    token_dropout_prob: float = 0.0,
    teacher_cache: Optional[Dict[str, Any]] = None,
    lambda_feat: float = 0.0,
    weight_decay: float = 1e-2,
    neutralize_length_feats: bool = False,
    val_formal_hard_records: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Trains MorphoContrastiveDetector with ContextualSemanticBackbone and MorphemeEncoder.
    Supports DeterministicKazakhTokenizer (v1 and subword_compact modes),
    multiscale Transformer semantic representations, 24-D stylometric linguistic features,
    genre-balanced inverse square-root loss weighting, token-level dropout augmentation,
    unbiased out-of-fold KazRoBERTa logit distillation, and teacher feature projection alignment.
    Calibrates decision threshold strictly on val_records via Youden's J.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Ensure all train_records have a consistent string ID for weighting and teacher lookups
    aug_train_records = []
    for idx, r in enumerate(train_records):
        rc = dict(r)
        if "id" not in rc or rc["id"] is None or str(rc["id"]).strip() == "":
            rc["id"] = f"train_rec_{idx}"
        else:
            rc["id"] = str(rc["id"])
        aug_train_records.append(rc)
    train_records = aug_train_records

    # 1. Fit tokenizer exclusively on train records
    tokenizer = DeterministicKazakhTokenizer(
        vocab_size=vocab_size,
        max_length=max_seq_len,
        tokenizer_mode=tokenizer_mode,
    )
    train_texts = [str(r.get("text") or "") for r in train_records if r.get("text")]
    tokenizer.fit_on_texts(train_texts)

    # 2. Morpheme tokenizer
    morpheme_tokenizer = MorphemeTokenizer()
    morph_vocab_size = len(morpheme_tokenizer.vocab)

    # 3. Stylometric linguistic features
    if use_stylometric_features:
        from models.stylometric_features import (
            STYLOMETRIC_FEATURE_DIM,
            STYLOMETRIC_FEATURE_NAMES,
            fit_stylometric_scaler,
        )
        ling_feat_dim = STYLOMETRIC_FEATURE_DIM
        fst_ov = getattr(morpheme_tokenizer, "fst", None)
        ling_mean_raw, ling_std_raw = fit_stylometric_scaler(train_texts, fst_overlay=fst_ov)
        ling_mean_list = [float(x) for x in ling_mean_raw]
        ling_std_list = [float(x) for x in ling_std_raw]
        if neutralize_length_feats:
            # Neutralize length-confounded stylometric features uniformly across train, val, and ONNX export
            from src.models.teacher_cache import LENGTH_CONFOUNDED_STYLOMETRICS
            for j, fname in enumerate(STYLOMETRIC_FEATURE_NAMES):
                if fname in LENGTH_CONFOUNDED_STYLOMETRICS:
                    ling_mean_list[j] = 0.0
                    ling_std_list[j] = 1e6
    else:
        ling_feat_dim = 0
        ling_mean_list, ling_std_list = None, None

    # 4. Genre balance weights strictly on train_records
    if use_genre_balance:
        genre_weights = compute_inverse_sqrt_genre_weights(train_records)
        id_to_weight = {str(r["id"]): float(genre_weights[i]) for i, r in enumerate(train_records)}
    else:
        id_to_weight = None

    # 5. Model construction
    teacher_dim = 0
    if teacher_cache is not None and lambda_feat > 0.0:
        teacher_dim = int(teacher_cache.get("teacher_dim", 768))

    model_cfg = {
        "architecture": "MorphoContrastiveDetector_DualStream",
        "vocab_size": vocab_size,
        "morpheme_vocab_size": morph_vocab_size,
        "embed_dim": embed_dim,
        "max_seq_len": max_seq_len,
        "lambda_supcon": lambda_supcon,
        "seed": seed,
        "backbone_type": backbone_type,
        "num_transformer_layers": num_transformer_layers,
        "nhead": nhead,
        "use_multiscale_conv": use_multiscale_conv,
        "tokenizer_mode": tokenizer_mode,
        "ling_feat_dim": ling_feat_dim,
        "teacher_feat_dim": teacher_dim,
        "proj_dim": min(64, embed_dim) if embed_dim <= 64 else 128,
        "dropout": 0.1,
    }
    if ling_feat_dim > 0:
        model_cfg["ling_feat_mean"] = ling_mean_list
        model_cfg["ling_feat_std"] = ling_std_list

    model = build_dual_stream_detector_from_config(model_cfg, include_teacher_head=(teacher_dim > 0))
    model.to(device)

    # 6. Optimization
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n_batches = max(1, (len(train_records) + batch_size - 1) // batch_size)
    total_steps = epochs * n_batches
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_steps), eta_min=lr * 0.05
    )

    history: List[Dict[str, Any]] = []
    best_val_roc_auc = -1.0
    best_sel_score = -1.0
    best_state_dict = copy.deepcopy(model.state_dict())
    alpha_kd = float(alpha_kd)
    T_kd = float(temperature_kd)

    # 5.5 Pre-encode all training inputs once to accelerate multi-epoch training
    all_train_texts = [str(r.get("text") or "") for r in train_records]
    full_tok_res = tokenizer(all_train_texts, max_length=max_seq_len, return_tensors="pt")
    train_input_ids = full_tok_res["input_ids"].to(device)
    train_attention_mask = full_tok_res["attention_mask"].to(device)

    full_morph_batch = morpheme_tokenizer.batch_encode(all_train_texts, max_length=max_seq_len)
    if not isinstance(full_morph_batch, torch.Tensor):
        train_morph_ids = torch.tensor(full_morph_batch, dtype=torch.long, device=device)
    else:
        train_morph_ids = full_morph_batch.to(device)

    if ling_feat_dim > 0:
        from models.stylometric_features import extract_stylometric_matrix
        full_ling_mat = extract_stylometric_matrix(
            all_train_texts,
            fst_overlay=getattr(morpheme_tokenizer, "fst", None),
            mean=ling_mean_list,
            std=ling_std_list,
        )
        train_ling_feats = torch.tensor(full_ling_mat, dtype=torch.float32, device=device)
    else:
        train_ling_feats = None

    train_labels = torch.tensor(
        [int(r.get("label", 0)) for r in train_records], dtype=torch.long, device=device
    )

    if use_genre_balance and id_to_weight is not None:
        train_weights = torch.tensor(
            [id_to_weight.get(str(r.get("id", "")), 1.0) for r in train_records],
            dtype=torch.float32,
            device=device,
        )
    else:
        train_weights = None

    # Pre-cache teacher logits and features for all training records if available
    train_t_logits = None
    if teacher_cache is not None and "id_to_oof_logit" in teacher_cache:
        id_to_oof = teacher_cache["id_to_oof_logit"]
        cached_t_logits = []
        for r in train_records:
            rid = str(r.get("id", ""))
            if rid in id_to_oof:
                cached_t_logits.append(id_to_oof[rid])
            else:
                lbl = int(r.get("label", 0))
                cached_t_logits.append([-2.0, 2.0] if lbl == 1 else [2.0, -2.0])
        train_t_logits = torch.tensor(np.array(cached_t_logits), dtype=torch.float32, device=device)
    elif teacher_probs is not None:
        cached_t_probs = [
            float(teacher_probs.get(r.get("id", ""), float(r.get("label", 0))))
            for r in train_records
        ]
        t_arr = np.array([[1.0 - p, p] for p in cached_t_probs], dtype=np.float32)
        log_teacher = np.log(np.clip(t_arr, 1e-7, 1.0))
        train_t_logits = torch.tensor(log_teacher, dtype=torch.float32, device=device)

    train_t_feats = None
    if teacher_cache is not None and "id_to_feature" in teacher_cache and lambda_feat > 0.0:
        id_to_feat = teacher_cache["id_to_feature"]
        t_dim = int(teacher_cache.get("teacher_dim", 768))
        cached_t_feats = []
        for r in train_records:
            rid = str(r.get("id", ""))
            if rid in id_to_feat:
                cached_t_feats.append(id_to_feat[rid])
            else:
                cached_t_feats.append(np.zeros((t_dim,), dtype=np.float32))
        t_feats_raw = torch.tensor(np.array(cached_t_feats), dtype=torch.float32, device=device)
        train_t_feats = F.normalize(t_feats_raw, p=2, dim=-1)

    epoch_rng = random.Random(seed)
    n_train_records = len(train_records)

    for epoch in range(epochs):
        model.train()
        indices = list(range(n_train_records))
        epoch_rng.shuffle(indices)

        epoch_loss_sum = 0.0
        n_train_batches = 0

        for i in range(0, n_train_records, batch_size):
            chunk_indices = indices[i : i + batch_size]
            idx_t = torch.tensor(chunk_indices, dtype=torch.long, device=device)

            b_input_ids = train_input_ids[idx_t]
            b_attention_mask = train_attention_mask[idx_t]
            b_morph_ids = train_morph_ids[idx_t]
            b_labels = train_labels[idx_t]

            if token_dropout_prob > 0.0:
                b_input_ids = b_input_ids.clone()
                non_special = (b_input_ids > 3) & (b_attention_mask == 1)
                drop_mask = (torch.rand_like(b_input_ids, dtype=torch.float32) < token_dropout_prob) & non_special
                b_input_ids[drop_mask] = 3

            kwargs: Dict[str, Any] = {}
            if ling_feat_dim > 0 and train_ling_feats is not None:
                kwargs["ling_feats"] = train_ling_feats[idx_t]

            optimizer.zero_grad()
            out = model(
                input_ids=b_input_ids,
                attention_mask=b_attention_mask,
                morpheme_ids=b_morph_ids,
                labels=b_labels,
                **kwargs,
            )

            if use_genre_balance and train_weights is not None:
                b_w = train_weights[idx_t]
                b_w_sum = torch.clamp(b_w.sum(), min=1e-6)
                unreduced_ce = F.cross_entropy(out["logits"], b_labels, reduction="none")
                ce_loss = (unreduced_ce * b_w).sum() / b_w_sum
            else:
                b_w = None
                b_w_sum = None
                ce_loss = out["ce_loss"]

            supcon_loss = out.get("supcon_loss", 0.0)

            if train_t_logits is not None:
                t_logits_t = train_t_logits[idx_t]
                soft_teacher = F.softmax(t_logits_t / T_kd, dim=-1)
                if use_genre_balance and b_w is not None:
                    kl_per_sample = F.kl_div(
                        F.log_softmax(out["logits"] / T_kd, dim=-1),
                        soft_teacher,
                        reduction="none",
                    ).sum(dim=-1)
                    loss_kd = ((kl_per_sample * b_w).sum() / b_w_sum) * (T_kd * T_kd)
                else:
                    loss_kd = F.kl_div(
                        F.log_softmax(out["logits"] / T_kd, dim=-1),
                        soft_teacher,
                        reduction="batchmean",
                    ) * (T_kd * T_kd)
                cls_loss = (1.0 - alpha_kd) * ce_loss + alpha_kd * loss_kd
            else:
                cls_loss = ce_loss

            batch_loss = cls_loss + lambda_supcon * supcon_loss

            if train_t_feats is not None and "teacher_pred" in out:
                t_feats = train_t_feats[idx_t]
                s_feats = out["teacher_pred"]
                if use_genre_balance and b_w is not None:
                    cos_per_sample = 1.0 - (s_feats * t_feats).sum(dim=-1)
                    l1_per_sample = F.smooth_l1_loss(s_feats, t_feats, reduction="none").mean(dim=-1)
                    feat_loss = ((cos_per_sample + l1_per_sample) * b_w).sum() / b_w_sum
                else:
                    cos_dist = (1.0 - (s_feats * t_feats).sum(dim=-1)).mean()
                    l1_dist = F.smooth_l1_loss(s_feats, t_feats)
                    feat_loss = cos_dist + l1_dist
                batch_loss = batch_loss + lambda_feat * feat_loss

            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            epoch_loss_sum += float(batch_loss.item())
            n_train_batches += 1

        avg_train_loss = epoch_loss_sum / max(1, n_train_batches)

        # Validation evaluation
        val_eval = evaluate_detector_on_split(
            model=model,
            tokenizer=tokenizer,
            morpheme_tokenizer=morpheme_tokenizer,
            records=val_records,
            threshold=0.5,
            max_seq_len=max_seq_len,
            ling_feat_mean=ling_mean_list,
            ling_feat_std=ling_std_list,
        )
        val_roc_auc = val_eval["roc_auc"]

        per_g = val_eval.get("per_genre", {})
        g_aucs = [float(v["roc_auc"]) for v in per_g.values() if isinstance(v, dict) and "roc_auc" in v]
        macro_genre_auc = float(np.mean(g_aucs)) if g_aucs else val_roc_auc
        sel_score = (0.5 * val_roc_auc + 0.5 * macro_genre_auc) if (use_genre_balance and g_aucs) else val_roc_auc

        hist_entry: Dict[str, Any] = {
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_roc_auc": val_roc_auc,
            "macro_genre_auc": macro_genre_auc,
            "sel_score": sel_score,
        }
        if val_formal_hard_records:
            val_fh_eval = evaluate_detector_on_split(
                model=model,
                tokenizer=tokenizer,
                morpheme_tokenizer=morpheme_tokenizer,
                records=val_formal_hard_records,
                threshold=0.5,
                max_seq_len=max_seq_len,
                ling_feat_mean=ling_mean_list,
                ling_feat_std=ling_std_list,
            )
            hist_entry["val_formal_hard_roc_auc"] = float(val_fh_eval["roc_auc"])

        history.append(hist_entry)

        if sel_score >= best_sel_score:
            best_sel_score = sel_score
            best_val_roc_auc = val_roc_auc
            best_state_dict = copy.deepcopy(model.state_dict())

    # Restore best checkpoint
    model.load_state_dict(best_state_dict)
    model.eval()

    # Calibrate decision threshold strictly on validation split
    val_eval_best = evaluate_detector_on_split(
        model=model,
        tokenizer=tokenizer,
        morpheme_tokenizer=morpheme_tokenizer,
        records=val_records,
        threshold=0.5,
        max_seq_len=max_seq_len,
        ling_feat_mean=ling_mean_list,
        ling_feat_std=ling_std_list,
    )
    val_y_true = np.array([int(r.get("label", 0)) for r in val_records], dtype=int)
    val_y_scores = np.array(val_eval_best["probabilities"], dtype=float)
    calibrated_threshold = calibrate_youden_threshold(val_y_true, val_y_scores)

    final_val_metrics = evaluate_detector_on_split(
        model=model,
        tokenizer=tokenizer,
        morpheme_tokenizer=morpheme_tokenizer,
        records=val_records,
        threshold=calibrated_threshold,
        max_seq_len=max_seq_len,
        ling_feat_mean=ling_mean_list,
        ling_feat_std=ling_std_list,
    )

    clean_state_dict = {
        k: v for k, v in best_state_dict.items() if not k.startswith("teacher_proj.")
    }

    model_config_fields = {
        "architecture": "MorphoContrastiveDetector_DualStream",
        "vocab_size": vocab_size,
        "morpheme_vocab_size": morph_vocab_size,
        "embed_dim": embed_dim,
        "max_seq_len": max_seq_len,
        "calibrated_threshold": calibrated_threshold,
        "lambda_supcon": lambda_supcon,
        "seed": seed,
        "backbone_type": backbone_type,
        "num_transformer_layers": num_transformer_layers,
        "nhead": nhead,
        "use_multiscale_conv": use_multiscale_conv,
        "tokenizer_mode": tokenizer_mode,
        "ling_feat_dim": ling_feat_dim,
    }
    if ling_feat_dim > 0:
        model_config_fields["ling_feat_mean"] = ling_mean_list
        model_config_fields["ling_feat_std"] = ling_std_list

    return {
        "model": model,
        "tokenizer": tokenizer,
        "morpheme_tokenizer": morpheme_tokenizer,
        "calibrated_threshold": calibrated_threshold,
        "best_val_roc_auc": best_val_roc_auc,
        "history": history,
        "val_metrics": final_val_metrics,
        "clean_state_dict": clean_state_dict,
        "model_config_fields": model_config_fields,
    }


def generate_dual_stream_kaggle_kernel(
    root_dir: str,
    output_dir: Optional[str] = None,
    kernel_slug: Optional[str] = None,
) -> Dict[str, str]:
    """
    Generates self-contained Kaggle Dual Tesla T4 5-stage KazRoBERTa ablation kernel
    and metadata JSON file. Uses ``KAGGLE_KERNEL_SLUG`` env var when ``kernel_slug``
    is omitted. Embeds compressed kazai_bench_v2_train.csv, kazai_bench_v2_test.csv,
    and kazai_bench_v2_cross_domain.json.
    """
    target_dir = (
        output_dir
        if output_dir is not None
        else os.path.join(root_dir, "kaggle_runner", "kernels", "dual_stream_trainer")
    )
    os.makedirs(target_dir, exist_ok=True)

    # 1. Read and compress datasets
    train_path = os.path.join(root_dir, "data", "kazai_bench_v2_train.csv")
    test_path = os.path.join(root_dir, "data", "kazai_bench_v2_test.csv")
    cross_path = os.path.join(root_dir, "data", "kazai_bench_v2_cross_domain.json")

    with open(train_path, "rb") as f:
        train_b64 = base64.b64encode(zlib.compress(f.read(), level=9)).decode("ascii")
    with open(test_path, "rb") as f:
        test_b64 = base64.b64encode(zlib.compress(f.read(), level=9)).decode("ascii")
    with open(cross_path, "rb") as f:
        cross_b64 = base64.b64encode(zlib.compress(f.read(), level=9)).decode("ascii")

    # 2. Build metadata JSON
    resolved_slug = (
        kernel_slug
        or os.environ.get("KAGGLE_KERNEL_SLUG")
        or "anonymous/kazakh-gpu-runner-nb"
    )
    meta_payload = {
        "id": resolved_slug,
        "title": "kazakh-gpu-runner-nb",
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "accelerator": "gpu_t4_x2",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    meta_path = os.path.join(target_dir, "kernel-metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(meta_payload, indent=2) + "\n")

    # 3. Construct self-contained kernel.py
    kernel_code = f'''# -*- coding: utf-8 -*-
"""
Kaggle Dual Tesla T4 5-Stage KazRoBERTa Ablation and Teacher Distillation Pipeline.
Evaluates:
  1. KazRoBERTa Pure (raw text, CE loss)
  2. KazRoBERTa + Hybrid FST (FST segmented text, CE loss)
  3. Single-Stream KazRoBERTa + SupCon (CE + 0.5 * SupConLoss)
  4. Dual-Stream KazRoBERTa + MorphemeEncoder (CE-Only, lambda_supcon = 0.0)
  5. Morpho-SupCon KazRoBERTa Full Dual-Stream (CE + 0.5 * SupConLoss)
Outputs:
  - kazai_bench_v2_5stage_ablation.json (metrics, per-genre, lengths, McNemar test)
  - teacher_logits_v2.json (teacher probabilities for train split distillation)
  - model.onnx (FP32 ONNX export if onnx is installed)
"""

import base64
import copy
import csv
import io
import json
import math
import os
import random
import re
import sys
import unicodedata
import zlib
from collections import Counter

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import AutoModel, AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    AutoModel = None
    AutoTokenizer = None
    HAS_TRANSFORMERS = False

TRAIN_B64 = "{train_b64}"
TEST_B64 = "{test_b64}"
CROSS_B64 = "{cross_b64}"

MODEL_NAME = "kz-transformers/kaz-roberta-conversational"


def load_embedded_data():
    train_bytes = zlib.decompress(base64.b64decode(TRAIN_B64))
    test_bytes = zlib.decompress(base64.b64decode(TEST_B64))
    cross_bytes = zlib.decompress(base64.b64decode(CROSS_B64))

    train_rows = list(csv.DictReader(io.StringIO(train_bytes.decode("utf-8"))))
    test_rows = list(csv.DictReader(io.StringIO(test_bytes.decode("utf-8"))))
    cross_rows = json.loads(cross_bytes.decode("utf-8"))
    return train_rows, test_rows, cross_rows


def stratified_split(records, val_ratio=0.10, seed=42):
    genres = {{}}
    for r in records:
        g = str(r.get("domain") or r.get("genre") or "unknown")
        genres.setdefault(g, []).append(r)

    rng = random.Random(seed)
    train_out, val_out = [], []
    for g in sorted(genres.keys()):
        items = sorted(genres[g], key=lambda x: str(x.get("id", "")))
        h_bucket = [r for r in items if int(r.get("label", 0)) == 0]
        a_bucket = [r for r in items if int(r.get("label", 0)) == 1]
        rng.shuffle(h_bucket)
        rng.shuffle(a_bucket)

        n_pairs = min(len(h_bucket), len(a_bucket))
        if n_pairs > 0:
            k_val = int(round(n_pairs * val_ratio))
            if val_ratio > 0.0 and n_pairs > 1:
                k_val = max(1, k_val)
            max_val = min(max(0, len(h_bucket) - 1), max(0, len(a_bucket) - 1))
            k_val = min(k_val, max_val)

            val_out.extend(h_bucket[:k_val])
            val_out.extend(a_bucket[:k_val])
            train_out.extend(h_bucket[k_val:n_pairs])
            train_out.extend(a_bucket[k_val:n_pairs])

        excess_h = h_bucket[n_pairs:]
        excess_a = a_bucket[n_pairs:]
        for excess in [excess_h, excess_a]:
            if excess:
                k_excess = int(round(len(excess) * val_ratio))
                val_out.extend(excess[:k_excess])
                train_out.extend(excess[k_excess:])

    return train_out, val_out


# Morphological rules and tokenizer
KAZAKH_AFFIXES = sorted([
    "-ның", "-нің", "-дың", "-дің", "-тың", "-тің",
    "-ға", "-ге", "-қа", "-ке", "-на", "-не",
    "-ны", "-ні", "-ды", "-ді", "-ты", "-ті", "-н",
    "-да", "-де", "-та", "-те", "-нда", "-нде",
    "-дан", "-ден", "-тан", "-тен", "-нан", "-нен",
    "-мен", "-бен", "-пен",
    "-лар", "-лер", "-дар", "-дер", "-тар", "-тер",
    "-ым", "-ім", "-м", "-ымыз", "-іміз", "-мыз", "-міз",
    "-ың", "-ің", "-ң", "-ыңыз", "-іңіз", "-ңыз", "-ңіз",
    "-ы", "-і", "-сы", "-сі",
    "-ған", "-ген", "-қан", "-кен", "-ар", "-ер", "-р",
    "-мақ", "-мек", "-бақ", "-бек", "-пақ", "-пек",
    "-а", "-е", "-й", "-ып", "-іп", "-п",
    "-ады", "-еді", "-йды", "-йді",
    "-ба", "-бе", "-па", "-пе", "-ма", "-ме",
    "-ла", "-ле", "-да", "-де", "-та", "-те",
    "-лық", "-лік", "-дық", "-дік", "-тық", "-тік",
    "-шы", "-ші",
    "-ғой", "-қой", "-мыс", "-міс", "-ау",
], key=lambda x: -len(x))


class StandaloneMorphemeTokenizer:
    def __init__(self):
        special = ["<PAD>", "<UNK>", "<ROOT>", "<LOAN>", "<NOMINAL>", "<VERBAL>", "<EOS>"]
        self.vocab = {{tok: i for i, tok in enumerate(special)}}
        for sfx in KAZAKH_AFFIXES:
            if sfx not in self.vocab:
                self.vocab[sfx] = len(self.vocab)
        self.pad_id = self.vocab["<PAD>"]
        self.unk_id = self.vocab["<UNK>"]
        self.root_id = self.vocab["<ROOT>"]

    def segment_word(self, word):
        w = word.lower().strip()
        if not w:
            return []
        tokens = []
        cur = w
        while True:
            matched = False
            for sfx in KAZAKH_AFFIXES:
                pure = sfx[1:]
                if cur.endswith(pure) and len(cur) > len(pure):
                    tokens.append(sfx)
                    cur = cur[:-len(pure)]
                    matched = True
                    break
            if not matched:
                break
        tokens.append("<ROOT>")
        tokens.reverse()
        return tokens

    def tokenize_text(self, text):
        words = re.findall(r"[а-яёәіңғүұқөһa-z0-9]+", str(text).lower())
        tokens = []
        for w in words:
            tokens.extend(self.segment_word(w))
        return tokens

    def batch_encode(self, texts, max_length=128):
        batch = []
        for t in texts:
            toks = self.tokenize_text(t)[:max_length]
            ids = [self.vocab.get(tok, self.unk_id) for tok in toks]
            if len(ids) < max_length:
                ids = ids + [self.pad_id] * (max_length - len(ids))
            batch.append(ids)
        return torch.tensor(batch, dtype=torch.long)


class MorphemeEncoder(nn.Module):
    def __init__(self, vocab_size=128, embed_dim=768, num_layers=1, nhead=4, dim_feedforward=512, max_pos=256, dropout=0.1):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embed_dim = int(embed_dim)
        self.max_pos = int(max_pos)
        self.embedding = nn.Embedding(self.vocab_size, self.embed_dim)
        self.pos_embedding = nn.Embedding(self.max_pos, self.embed_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

    def forward(self, morpheme_ids, attention_mask=None):
        seq_len = morpheme_ids.shape[1]
        pos = torch.arange(seq_len, device=morpheme_ids.device).unsqueeze(0).clamp(max=self.max_pos - 1)
        emb = self.embedding(morpheme_ids) + self.pos_embedding(pos)
        if attention_mask is not None:
            mask = (attention_mask == 0)
            out = self.transformer(emb, src_key_padding_mask=mask)
            mask_exp = attention_mask.unsqueeze(-1).float()
            denom = torch.clamp(mask_exp.sum(dim=1), min=1e-8)
            return torch.sum(out * mask_exp, dim=1) / denom
        out = self.transformer(emb)
        return torch.mean(out, dim=1)


class SupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, features, labels):
        device = features.device
        b = features.shape[0]
        if b <= 1:
            return torch.tensor(0.0, device=device, requires_grad=True)

        if len(features.shape) == 2:
            features = features.unsqueeze(1)

        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)

        contrast_feature = features[:, 0]
        dot = torch.matmul(contrast_feature, contrast_feature.T) / self.temperature
        logits_max, _ = torch.max(dot, dim=1, keepdim=True)
        logits = dot - logits_max.detach()

        logits_mask = torch.scatter(torch.ones_like(mask), 1, torch.arange(b, device=device).view(-1, 1), 0)
        mask = mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)

        mask_sum = mask.sum(1)
        mean_log_prob_pos = (mask * log_prob).sum(1) / torch.clamp(mask_sum, min=1.0)
        loss = -mean_log_prob_pos.mean()
        return loss


class MorphoContrastiveDetector(nn.Module):
    def __init__(self, backbone, morpheme_vocab_size=128, embed_dim=768, proj_dim=128, lambda_supcon=0.5, has_morph=True):
        super().__init__()
        self.backbone = backbone
        self.embed_dim = int(embed_dim)
        self.proj_dim = int(proj_dim)
        self.lambda_supcon = float(lambda_supcon)
        self.has_morph = bool(has_morph)

        if self.has_morph:
            self.morph_encoder = MorphemeEncoder(vocab_size=morpheme_vocab_size, embed_dim=self.embed_dim)
            self.gate_fc = nn.Linear(self.embed_dim * 2, self.embed_dim)
        else:
            self.morph_encoder = None
            self.gate_fc = None

        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(self.embed_dim, 2),
        )
        self.projection_head = nn.Sequential(
            nn.Linear(self.embed_dim, 256),
            nn.ReLU(),
            nn.Linear(256, self.proj_dim),
        )
        self.ce_loss_fn = nn.CrossEntropyLoss()
        self.supcon_loss_fn = SupConLoss(temperature=0.07)

    def forward(self, input_ids, attention_mask=None, morpheme_ids=None, labels=None):
        if attention_mask is None:
            attention_mask = (input_ids != 0).long()

        bb_out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        if hasattr(bb_out, "last_hidden_state"):
            h_sem = bb_out.last_hidden_state[:, 0, :]
        elif isinstance(bb_out, (tuple, list)):
            h_sem = bb_out[0][:, 0, :]
        else:
            h_sem = bb_out[:, 0, :]

        if self.has_morph and morpheme_ids is not None:
            m_mask = (morpheme_ids != 0).long()
            h_morph = self.morph_encoder(morpheme_ids, attention_mask=m_mask)
            combined = torch.cat([h_sem, h_morph], dim=-1)
            gate = torch.sigmoid(self.gate_fc(combined))
            h_fused = gate * h_sem + (1.0 - gate) * h_morph
        else:
            gate = torch.ones_like(h_sem)
            h_fused = h_sem

        logits = self.classifier(h_fused)
        proj = F.normalize(self.projection_head(h_fused), p=2, dim=-1)

        loss = None
        ce_loss = None
        supcon_loss = None
        if labels is not None:
            ce_loss = self.ce_loss_fn(logits, labels)
            if self.lambda_supcon > 0.0:
                supcon_loss = self.supcon_loss_fn(proj, labels)
                loss = ce_loss + self.lambda_supcon * supcon_loss
            else:
                supcon_loss = torch.tensor(0.0, device=logits.device)
                loss = ce_loss

        return {{
            "logits": logits,
            "proj": proj,
            "gate": gate,
            "h_fused": h_fused,
            "loss": loss,
            "ce_loss": ce_loss,
            "supcon_loss": supcon_loss,
        }}


def compute_mcnemar_test(y_true, preds_a, preds_b):
    y_true = np.asarray(y_true)
    correct_a = (preds_a == y_true)
    correct_b = (preds_b == y_true)
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    total_disc = b + c
    if total_disc == 0:
        return {{"statistic": 0.0, "p_value": 1.0, "b": b, "c": c}}
    stat = float(((abs(b - c) - 1.0) ** 2) / total_disc)
    try:
        from scipy.stats import chi2
        p_val = float(chi2.sf(stat, df=1))
    except Exception:
        p_val = float(math.erfc(math.sqrt(max(0.0, stat)) / math.sqrt(2.0)))
    return {{"statistic": stat, "p_value": p_val, "b": b, "c": c}}


def _tokenize_batch(tokenizer, texts, max_length=128):
    if hasattr(tokenizer, "batch_encode_plus"):
        return tokenizer.batch_encode_plus(
            texts,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
    try:
        return tokenizer(
            texts,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
    except TypeError:
        return tokenizer(texts, max_length=max_length, return_tensors="pt")


def evaluate_split(model, tokenizer, morpheme_tokenizer, records, device, max_seq_len=128, fst_text_tokenizer=None):
    model.eval()
    all_probs = []
    all_preds = []
    all_gates = []
    y_true = [int(r.get("label", 0)) for r in records]

    batch_size = 64
    with torch.no_grad():
        for i in range(0, len(records), batch_size):
            chunk = records[i : i + batch_size]
            texts = [str(r.get("text") or "") for r in chunk]
            if fst_text_tokenizer is not None:
                texts = [" ".join(fst_text_tokenizer.tokenize_text(t)) for t in texts]

            tok_out = _tokenize_batch(tokenizer, texts, max_length=max_seq_len)
            input_ids = tok_out["input_ids"].to(device)
            attention_mask = tok_out["attention_mask"].to(device)

            if morpheme_tokenizer is not None:
                morph_ids = morpheme_tokenizer.batch_encode(texts, max_length=max_seq_len).to(device)
            else:
                morph_ids = None

            out = model(input_ids=input_ids, attention_mask=attention_mask, morpheme_ids=morph_ids)
            probs = F.softmax(out["logits"], dim=-1)[:, 1].cpu().numpy()
            all_probs.extend(probs.tolist())
            all_preds.extend((probs >= 0.5).astype(int).tolist())

            if out["gate"] is not None:
                all_gates.append(out["gate"].cpu().numpy())

    y_true_np = np.array(y_true)
    y_probs_np = np.array(all_probs)
    y_preds_np = np.array(all_preds)

    if len(np.unique(y_true_np)) > 1:
        roc_auc = float(roc_auc_score(y_true_np, y_probs_np))
        fpr, tpr, _ = roc_curve(y_true_np, y_probs_np)
        fnr = 1.0 - tpr
        eer_idx = int(np.nanargmin(np.abs(fnr - fpr)))
        eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    else:
        roc_auc = 0.5
        eer = 0.5

    acc = float(accuracy_score(y_true_np, y_preds_np))
    f1 = float(f1_score(y_true_np, y_preds_np, zero_division=0))

    gate_mean = float(np.mean(np.concatenate(all_gates))) if all_gates else 0.5
    gate_std = float(np.std(np.concatenate(all_gates))) if all_gates else 0.0

    return {{
        "roc_auc": roc_auc,
        "eer": eer,
        "accuracy": acc,
        "f1": f1,
        "gate_mean": gate_mean,
        "gate_std": gate_std,
        "probabilities": all_probs,
        "predictions": all_preds,
    }}


def run_5stage_ablation():
    print("Loading datasets...")
    train_rows, test_rows, cross_rows = load_embedded_data()
    train_split, val_split = stratified_split(train_rows, val_ratio=0.10, seed=42)
    print(f"Data: train={{len(train_split)}}, val={{len(val_split)}}, test={{len(test_rows)}}, cross={{len(cross_rows)}}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Target device: {{device}} (count={{torch.cuda.device_count() if torch.cuda.is_available() else 0}})")

    morph_tok = StandaloneMorphemeTokenizer()

    # Model tokenizer
    if HAS_TRANSFORMERS:
        try:
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        except Exception as e:
            print(f"Falling back to basic tokenizer: {{e}}")
            from src.models.kazakh_tokenizer import DeterministicKazakhTokenizer
            tokenizer = DeterministicKazakhTokenizer(vocab_size=8192, max_length=128)
            tokenizer.fit_on_texts([r["text"] for r in train_split])
    else:
        from src.models.kazakh_tokenizer import DeterministicKazakhTokenizer
        tokenizer = DeterministicKazakhTokenizer(vocab_size=8192, max_length=128)
        tokenizer.fit_on_texts([r["text"] for r in train_split])

    stages_config = [
        {{"name": "Stage 1: KazRoBERTa Pure", "has_morph": False, "lambda_supcon": 0.0, "use_fst_text": False}},
        {{"name": "Stage 2: KazRoBERTa + Hybrid FST", "has_morph": False, "lambda_supcon": 0.0, "use_fst_text": True}},
        {{"name": "Stage 3: Single-Stream KazRoBERTa + SupCon", "has_morph": False, "lambda_supcon": 0.5, "use_fst_text": False}},
        {{"name": "Stage 4: Dual-Stream KazRoBERTa + MorphemeEncoder (CE-Only)", "has_morph": True, "lambda_supcon": 0.0, "use_fst_text": False}},
        {{"name": "Stage 5: Morpho-SupCon KazRoBERTa Full Dual-Stream", "has_morph": True, "lambda_supcon": 0.5, "use_fst_text": False}},
    ]

    results = {{}}
    stage_predictions = {{}}
    stage5_model = None

    for cfg in stages_config:
        s_name = cfg["name"]
        print(f"--- Running {{s_name}} ---")

        if HAS_TRANSFORMERS:
            try:
                backbone = AutoModel.from_pretrained(MODEL_NAME)
                embed_dim = backbone.config.hidden_size
            except Exception:
                from src.models.contextual_backbone import ContextualSemanticBackbone
                backbone = ContextualSemanticBackbone(vocab_size=8192, embed_dim=128, max_pos=256)
                embed_dim = 128
        else:
            from src.models.contextual_backbone import ContextualSemanticBackbone
            backbone = ContextualSemanticBackbone(vocab_size=8192, embed_dim=128, max_pos=256)
            embed_dim = 128

        model = MorphoContrastiveDetector(
            backbone=backbone,
            morpheme_vocab_size=len(morph_tok.vocab),
            embed_dim=embed_dim,
            proj_dim=128,
            lambda_supcon=cfg["lambda_supcon"],
            has_morph=cfg["has_morph"],
        ).to(device)

        if torch.cuda.device_count() > 1:
            print(f"Detected {{torch.cuda.device_count()}} GPUs (training on single device for exact SupCon batches)")

        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5 if HAS_TRANSFORMERS else 3e-3, weight_decay=1e-2)

        # Train 3 epochs for fast ablation convergence on Kaggle T4
        epochs = 3
        batch_size = 32
        for ep in range(epochs):
            model.train()
            train_items = list(train_split)
            random.shuffle(train_items)
            for i in range(0, len(train_items), batch_size):
                chunk = train_items[i : i + batch_size]
                texts = [str(r.get("text") or "") for r in chunk]
                if cfg["use_fst_text"]:
                    texts = [" ".join(morph_tok.tokenize_text(t)) for t in texts]

                labels = torch.tensor([int(r.get("label", 0)) for r in chunk], dtype=torch.long, device=device)

                tok_out = _tokenize_batch(tokenizer, texts, max_length=128)
                input_ids = tok_out["input_ids"].to(device)
                attention_mask = tok_out["attention_mask"].to(device)

                if cfg["has_morph"]:
                    morph_ids = morph_tok.batch_encode(texts, max_length=128).to(device)
                else:
                    morph_ids = None

                optimizer.zero_grad()
                out = model(input_ids=input_ids, attention_mask=attention_mask, morpheme_ids=morph_ids, labels=labels)
                out["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        # Evaluate on test & cross-domain
        morpheme_tok_for_eval = morph_tok if cfg["has_morph"] else None
        fst_text_tok_for_eval = morph_tok if cfg["use_fst_text"] else None
        test_eval = evaluate_split(
            model,
            tokenizer,
            morpheme_tok_for_eval,
            test_rows,
            device,
            fst_text_tokenizer=fst_text_tok_for_eval,
        )
        cross_eval = evaluate_split(
            model,
            tokenizer,
            morpheme_tok_for_eval,
            cross_rows,
            device,
            fst_text_tokenizer=fst_text_tok_for_eval,
        )

        results[s_name] = {{
            "test_roc_auc": test_eval["roc_auc"],
            "test_f1": test_eval["f1"],
            "test_accuracy": test_eval["accuracy"],
            "test_eer": test_eval["eer"],
            "cross_domain_roc_auc": cross_eval["roc_auc"],
            "cross_domain_f1": cross_eval["f1"],
            "cross_domain_accuracy": cross_eval["accuracy"],
            "gate_mean": test_eval["gate_mean"],
            "gate_std": test_eval["gate_std"],
        }}
        stage_predictions[s_name] = {{
            "test": test_eval["predictions"],
            "cross": cross_eval["predictions"],
        }}

        if "Stage 5" in s_name:
            stage5_model = model

    # McNemar tests
    y_test_true = [int(r.get("label", 0)) for r in test_rows]
    mcnemar_s5_vs_s1 = compute_mcnemar_test(
        y_test_true,
        stage_predictions["Stage 5: Morpho-SupCon KazRoBERTa Full Dual-Stream"]["test"],
        stage_predictions["Stage 1: KazRoBERTa Pure"]["test"],
    )
    mcnemar_s5_vs_s4 = compute_mcnemar_test(
        y_test_true,
        stage_predictions["Stage 5: Morpho-SupCon KazRoBERTa Full Dual-Stream"]["test"],
        stage_predictions["Stage 4: Dual-Stream KazRoBERTa + MorphemeEncoder (CE-Only)"]["test"],
    )

    ablation_payload = {{
        "stages": results,
        "mcnemar_test": {{
            "s5_vs_s1": mcnemar_s5_vs_s1,
            "s5_vs_s4": mcnemar_s5_vs_s4,
        }},
    }}

    with open("kazai_bench_v2_5stage_ablation.json", "w", encoding="utf-8") as f:
        json.dump(ablation_payload, f, indent=2)
    print("Saved kazai_bench_v2_5stage_ablation.json")

    # Save teacher logits from Stage 5 on train records
    if stage5_model is not None:
        train_eval = evaluate_split(stage5_model, tokenizer, morph_tok, train_rows, device)
        teacher_probs = {{r["id"]: float(prob) for r, prob in zip(train_rows, train_eval["probabilities"])}}
        with open("teacher_logits_v2.json", "w", encoding="utf-8") as f:
            json.dump(teacher_probs, f, indent=2)
        print("Saved teacher_logits_v2.json")

    # Attempt ONNX export if onnx is available
    try:
        import onnx
        if stage5_model is not None:
            stage5_model.eval()
            dummy_ids = torch.randint(0, 1000, (1, 128), dtype=torch.long).to(device)
            dummy_mask = torch.ones((1, 128), dtype=torch.long).to(device)
            dummy_morph = torch.randint(0, len(morph_tok.vocab), (1, 128), dtype=torch.long).to(device)

            class ExportWrapper(nn.Module):
                def __init__(self, m):
                    super().__init__()
                    self.m = m
                def forward(self, input_ids, attention_mask, morpheme_ids):
                    out = self.m(input_ids=input_ids, attention_mask=attention_mask, morpheme_ids=morpheme_ids)
                    return out["logits"], out["gate"]

            wrapper = ExportWrapper(stage5_model)
            torch.onnx.export(
                wrapper,
                (dummy_ids, dummy_mask, dummy_morph),
                "model.onnx",
                input_names=["input_ids", "attention_mask", "morpheme_ids"],
                output_names=["logits", "gate"],
                dynamic_axes={{
                    "input_ids": {{0: "batch_size", 1: "seq_len"}},
                    "attention_mask": {{0: "batch_size", 1: "seq_len"}},
                    "morpheme_ids": {{0: "batch_size", 1: "seq_len"}},
                    "logits": {{0: "batch_size"}},
                    "gate": {{0: "batch_size"}},
                }},
                opset_version=18,
            )
            print("Successfully exported model.onnx")
    except Exception as e:
        print(f"ONNX export skipped: {{e}}")


if __name__ == "__main__":
    run_5stage_ablation()
'''

    # Validate Python syntax of generated kernel code
    ast.parse(kernel_code)

    kernel_path = os.path.join(target_dir, "kernel.py")
    with open(kernel_path, "w", encoding="utf-8") as f:
        f.write(kernel_code)

    return {
        "kernel_py": os.path.abspath(kernel_path),
        "metadata_json": os.path.abspath(meta_path),
    }
