# -*- coding: utf-8 -*-
"""
scripts/evaluate_fever_checkpoint.py: Verified PyTorch Checkpoint & 16-D Morphological
Ablation Evaluator for the Kazakh-FEVER Test Suite.

Loads a trained MorphoNLIVerifier checkpoint strictly on CPU (or model device),
computes contextual [CLS] representations once under model.eval() + torch.no_grad(),
and evaluates all canonical 16-D morphological feature ablation modes plus a
Text-Only (zero morphological features) baseline with zero numerical drift relative
to full MorphoNLIVerifier.forward().
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from datetime import datetime, timezone
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.morpho_nli_verifier import (
    MorphoNLIVerifier,
    MorphologicalAffixExtractor,
    OfflineHeuristicNLIVerifier,
)
from scripts.run_verification_benchmark import compute_fever_score
from scripts.train_nli_verifier import (
    KazakhNLIDataset,
    PyTorchNLIWrapper,
    _extract_sentences,
    _load_jsonl,
    normalize_label,
    prepare_nli_pairs,
)

DEFAULT_CHECKPOINT_PATH = os.path.join("output", "best_ours_morpho_verifier.pt")
DEFAULT_TEST_PATH = os.path.join("data", "kazakh_fever_test.jsonl")
DEFAULT_CORPUS_PATH = os.path.join("data", "kazakh_knowledge_corpus.jsonl")
DEFAULT_BACKBONE_NAME = "kz-transformers/kaz-roberta-conversational"
DEFAULT_OUTPUT_JSON_PATH = os.path.join("data", "fever_checkpoint_eval_v2.json")
DEFAULT_OUTPUT_REPORT_PATH = os.path.join(
    "docs", "reports", "2026-11-13-fever-checkpoint-eval-v2-report.md"
)

LABEL2ID: Dict[str, int] = dict(KazakhNLIDataset.LABEL_TO_ID)
ID2LABEL: Dict[int, str] = dict(PyTorchNLIWrapper.ID_TO_LABEL)
CLASS_NAMES: Tuple[str, ...] = ("SUPPORTED", "REFUTES", "NOT_ENOUGH_INFO")
IGNORABLE_BUFFER_KEYS = frozenset({"encoder.embeddings.position_ids"})

_CANONICAL_ABLATION_NAMES: Tuple[str, ...] = (
    "Ours (Full Morpho Cross-Encoder)",
    "- Negation Alignment",
    "- Temporal / Calendar Conflicts",
    "- Evidentials & Epistemic Modals",
    "- FST Root Analysis",
    "Surface Token Overlap Only",
)

CANONICAL_ABLATION_MODES: List[Tuple[str, List[int]]] = [
    (name, list(MorphologicalAffixExtractor.ABLATION_MODES[name]))
    for name in _CANONICAL_ABLATION_NAMES
] + [("Text-Only (Zero Morpho Features)", list(range(16)))]

CORRECTED_ABLATION_MODES: List[Tuple[str, List[int]]] = [
    ("- Negation Group (dims 0,1,2)", [0, 1, 2]),
    ("- Temporal (dim 3)", [3]),
    ("- Numeric Mismatch (dim 4)", [4]),
    ("- Evidentials & Modals (dims 5,6,7,8)", [5, 6, 7, 8]),
    ("- FST Morpho Group (dims 9,11,12,13)", [9, 11, 12, 13]),
    (
        "True Surface Overlap Only (keep dim 10 only)",
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15],
    ),
    ("Text-Only (Zero Morpho Features)", list(range(16))),
]

FEATURE_INDEX_SCHEMA: List[Dict[str, Any]] = [
    {"index": 0, "name": "neg_c", "description": "Verbal/copular negation in claim"},
    {"index": 1, "name": "neg_e", "description": "Verbal/copular negation in evidence"},
    {"index": 2, "name": "neg_mismatch", "description": "Directional negation mismatch (XOR)"},
    {"index": 3, "name": "temporal_conflict", "description": "Temporal calendar year conflict"},
    {"index": 4, "name": "num_mismatch", "description": "Numerical quantity mismatch"},
    {"index": 5, "name": "evid_c", "description": "Evidential marker in claim"},
    {"index": 6, "name": "evid_e", "description": "Evidential marker in evidence"},
    {"index": 7, "name": "modal_nec", "description": "Modal necessity marker"},
    {"index": 8, "name": "modal_poss", "description": "Modal possibility marker"},
    {"index": 9, "name": "fst_overlap", "description": "FST root overlap ratio"},
    {"index": 10, "name": "surf_overlap", "description": "Surface token overlap ratio"},
    {"index": 11, "name": "lex_fst_divergence", "description": "Lexical-FST divergence"},
    {"index": 12, "name": "subj_match", "description": "Subject proper noun match"},
    {"index": 13, "name": "case_align", "description": "Case agreement alignment score"},
    {"index": 14, "name": "claim_len_norm", "description": "Normalized claim length"},
    {"index": 15, "name": "evidence_len_norm", "description": "Normalized evidence length"},
]

UPSTREAM_ABLATION_INDEX_AUDIT: Dict[str, Any] = {
    "source_file": "models/morpho_nli_verifier.py",
    "source_lines": "140-149 (ABLATION_MODES) vs 279-370 (extract_features)",
    "remediated": True,
    "remediation_date": "2026-11-13",
    "summary": (
        "Historical audit (remediated on 2026-11-13): prior versions of "
        "MorphologicalAffixExtractor.ABLATION_MODES exhibited off-by-one and incomplete "
        "feature-index mappings relative to the 16-D vector built in extract_features(). "
        "Upstream ABLATION_MODES now matches the corrected semantic groups, while both "
        "canonical modes (ablation_results / ablations) and explicit semantic groups "
        "including Numeric Mismatch (corrected_ablations) are reported for traceability."
    ),
    "feature_schema": FEATURE_INDEX_SCHEMA,
    "discrepancies": [
        {
            "upstream_mode": "- Negation Alignment",
            "upstream_mask_indices": [2],
            "corrected_mode": "- Negation Group (dims 0,1,2)",
            "corrected_mask_indices": [0, 1, 2],
            "issue": "Masks only dim 2 (neg_mismatch), leaving dims 0 (neg_c) and 1 (neg_e) active.",
        },
        {
            "upstream_mode": "- Temporal / Calendar Conflicts",
            "upstream_mask_indices": [3],
            "corrected_mode": "- Temporal (dim 3)",
            "corrected_mask_indices": [3],
            "issue": "No discrepancy: accurately masks dim 3 (temporal_conflict).",
        },
        {
            "upstream_mode": "- Evidentials & Epistemic Modals",
            "upstream_mask_indices": [4, 5, 6, 7],
            "corrected_mode": "- Evidentials & Modals (dims 5,6,7,8)",
            "corrected_mask_indices": [5, 6, 7, 8],
            "issue": (
                "Off-by-one shift: masks dim 4 (num_mismatch) instead of dim 8 (modal_poss), "
                "leaving modal_poss unmasked while ablating numerical mismatch."
            ),
        },
        {
            "upstream_mode": "- FST Root Analysis",
            "upstream_mask_indices": [8, 12, 13],
            "corrected_mode": "- FST Morpho Group (dims 9,11,12,13)",
            "corrected_mask_indices": [9, 11, 12, 13],
            "issue": (
                "Off-by-one and omission: mistakenly masks dim 8 (modal_poss) and omits "
                "dim 9 (fst_overlap) and dim 11 (lex_fst_divergence)."
            ),
        },
        {
            "upstream_mode": "Surface Token Overlap Only",
            "upstream_mask_indices": [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15],
            "corrected_mode": "True Surface Overlap Only (keep dim 10 only)",
            "corrected_mask_indices": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15],
            "issue": (
                "Omits dim 9 (fst_overlap), keeping both dim 9 (fst_overlap) and dim 10 "
                "(surf_overlap) active instead of surface token overlap alone."
            ),
        },
    ],
}


def _resolve_input_path(path: str) -> str:
    if os.path.exists(path):
        return os.path.abspath(path)
    alt = os.path.join(PROJECT_ROOT, path)
    if os.path.exists(alt):
        return os.path.abspath(alt)
    return os.path.abspath(path)


def _resolve_output_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    if os.path.abspath(os.getcwd()) == os.path.abspath(PROJECT_ROOT):
        return os.path.abspath(path)
    return os.path.abspath(os.path.join(PROJECT_ROOT, path))


def _load_from_pretrained_cache_first(
    loader_cls: Any,
    backbone_name: str,
    prefer_local: bool = True,
) -> Any:
    """
    Loads a HuggingFace config or tokenizer preferring the local cache when a checkpoint
    supplies all weights, with symmetric fallback between Hub and local cache.
    """
    if prefer_local:
        try:
            return loader_cls.from_pretrained(backbone_name, local_files_only=True)
        except TypeError:
            return loader_cls.from_pretrained(backbone_name)
        except Exception:
            return loader_cls.from_pretrained(backbone_name)
    try:
        return loader_cls.from_pretrained(backbone_name)
    except Exception as hub_exc:
        try:
            return loader_cls.from_pretrained(backbone_name, local_files_only=True)
        except Exception:
            raise hub_exc


def _load_checkpoint_sidecar_meta(checkpoint_path: Optional[str]) -> Dict[str, Any]:
    """Loads sibling `<checkpoint>.meta.json` or `<stem>.meta.json` sidecar metadata if present."""
    if not checkpoint_path:
        return {}
    resolved_ckpt = _resolve_input_path(checkpoint_path)
    stem, _ = os.path.splitext(resolved_ckpt)
    candidates = list(dict.fromkeys([f"{resolved_ckpt}.meta.json", f"{stem}.meta.json"]))
    for meta_path in candidates:
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    parsed = json.load(f)
                if isinstance(parsed, dict):
                    return dict(parsed)
            except Exception:
                return {}
    return {}


def _load_raw_checkpoint_state_dict(checkpoint_path: str) -> Tuple[Mapping[str, Any], str]:
    """Loads and validates a raw PyTorch state_dict mapping from disk on CPU."""
    resolved_ckpt = _resolve_input_path(checkpoint_path)
    if not os.path.isfile(resolved_ckpt):
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path} ({resolved_ckpt})")

    try:
        raw_obj = torch.load(resolved_ckpt, map_location="cpu", weights_only=True)
    except TypeError:
        raw_obj = torch.load(resolved_ckpt, map_location="cpu")
    if not isinstance(raw_obj, Mapping) or len(raw_obj) == 0:
        raise ValueError(
            f"Checkpoint '{resolved_ckpt}' must contain a non-empty state_dict mapping."
        )
    return raw_obj, resolved_ckpt


def _inspect_checkpoint_architecture(
    raw_sd: Mapping[str, Any],
    sidecar: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Infers fusion_mode, projection dims, and backbone metadata from checkpoint weights and sidecar."""
    sc = dict(sidecar) if isinstance(sidecar, Mapping) else {}
    fusion_mode = "gated_mlp" if "gate_proj.weight" in raw_sd else "linear"

    if fusion_mode == "gated_mlp" and "morpho_fc1.weight" in raw_sd:
        morpho_dim = int(raw_sd["morpho_fc1.weight"].shape[1])
    elif sc.get("morpho_dim") is not None:
        morpho_dim = int(sc["morpho_dim"])
    else:
        morpho_dim = 16

    if "classifier.weight" in raw_sd:
        num_classes = int(raw_sd["classifier.weight"].shape[0])
    elif sc.get("num_classes") is not None:
        num_classes = int(sc["num_classes"])
    else:
        num_classes = 3

    if fusion_mode == "gated_mlp" and "text_proj.weight" in raw_sd:
        hidden_dim = int(raw_sd["text_proj.weight"].shape[1])
    elif fusion_mode == "gated_mlp" and "text_norm.weight" in raw_sd:
        hidden_dim = int(raw_sd["text_norm.weight"].shape[0])
    elif fusion_mode == "linear" and "classifier.weight" in raw_sd:
        hidden_dim = int(raw_sd["classifier.weight"].shape[1]) - morpho_dim
    elif sc.get("hidden_dim") is not None:
        hidden_dim = int(sc["hidden_dim"])
    else:
        hidden_dim = 768

    if "text_proj.weight" in raw_sd:
        text_proj_dim = int(raw_sd["text_proj.weight"].shape[0])
    elif sc.get("text_proj_dim") is not None:
        text_proj_dim = int(sc["text_proj_dim"])
    else:
        text_proj_dim = 128

    if "morpho_fc1.weight" in raw_sd:
        morpho_proj_dim = int(raw_sd["morpho_fc1.weight"].shape[0])
    elif "gate_proj.weight" in raw_sd:
        morpho_proj_dim = int(raw_sd["gate_proj.weight"].shape[0])
    elif sc.get("morpho_proj_dim") is not None:
        morpho_proj_dim = int(sc["morpho_proj_dim"])
    else:
        morpho_proj_dim = 64

    backbone_name = sc.get("backbone_name") or sc.get("backbone_name_or_path") or None
    local_config_dir = sc.get("local_config_dir") or None

    return {
        "fusion_mode": fusion_mode,
        "hidden_dim": hidden_dim,
        "morpho_dim": morpho_dim,
        "num_classes": num_classes,
        "text_proj_dim": text_proj_dim,
        "morpho_proj_dim": morpho_proj_dim,
        "backbone_name": str(backbone_name) if backbone_name else None,
        "local_config_dir": str(local_config_dir) if local_config_dir else None,
    }


def load_morpho_verifier_checkpoint(model: Any, checkpoint_path: str) -> Dict[str, Any]:
    """
    Loads a PyTorch state_dict into MorphoNLIVerifier with strict key & shape verification.

    Validates fusion_mode consistency, allows only non-parameter
    `encoder.embeddings.position_ids` buffer differences across transformers versions,
    and fails loudly on any missing/unexpected learned weight or shape mismatch.
    """
    if model is None:
        raise ValueError("Target model instance must not be None.")
    if getattr(model, "encoder", None) is None:
        raise RuntimeError(
            "MorphoNLIVerifier.encoder is None; transformer backbone failed to initialize."
        )
    if getattr(model, "classifier", None) is None:
        raise RuntimeError("MorphoNLIVerifier.classifier is None.")

    raw_obj, resolved_ckpt = _load_raw_checkpoint_state_dict(checkpoint_path)
    sidecar = _load_checkpoint_sidecar_meta(resolved_ckpt)
    arch_info = _inspect_checkpoint_architecture(raw_obj, sidecar)

    ckpt_fusion_mode = arch_info["fusion_mode"]
    sidecar_fusion = sidecar.get("fusion_mode")
    if sidecar_fusion and str(sidecar_fusion) != ckpt_fusion_mode:
        raise RuntimeError(
            f"Checkpoint sidecar fusion_mode '{sidecar_fusion}' disagrees with "
            f"checkpoint weights fusion_mode '{ckpt_fusion_mode}' for '{resolved_ckpt}'."
        )

    model_fusion_mode = getattr(model, "fusion_mode", "linear")
    if model_fusion_mode != ckpt_fusion_mode:
        raise RuntimeError(
            f"Checkpoint fusion_mode '{ckpt_fusion_mode}' does not match "
            f"model fusion_mode '{model_fusion_mode}' for '{resolved_ckpt}'."
        )

    model_sd = model.state_dict()
    model_keys = set(model_sd.keys())
    ckpt_keys = set(raw_obj.keys())

    missing_non_buffer = sorted((model_keys - ckpt_keys) - IGNORABLE_BUFFER_KEYS)
    unexpected_non_buffer = sorted((ckpt_keys - model_keys) - IGNORABLE_BUFFER_KEYS)
    if missing_non_buffer or unexpected_non_buffer:
        raise RuntimeError(
            f"Checkpoint key mismatch for '{resolved_ckpt}': "
            f"missing={missing_non_buffer}, unexpected={unexpected_non_buffer}"
        )

    stripped_buffers = sorted((ckpt_keys - model_keys) & IGNORABLE_BUFFER_KEYS)
    filtered_sd: Dict[str, Any] = {
        k: v for k, v in raw_obj.items() if k in model_keys
    }
    for buf_key in sorted((model_keys - ckpt_keys) & IGNORABLE_BUFFER_KEYS):
        filtered_sd[buf_key] = model_sd[buf_key]

    shape_mismatches: List[str] = []
    for k, expected_tensor in model_sd.items():
        loaded_tensor = filtered_sd[k]
        if not isinstance(loaded_tensor, torch.Tensor):
            raise ValueError(f"Checkpoint entry '{k}' is not a torch.Tensor.")
        if tuple(loaded_tensor.shape) != tuple(expected_tensor.shape):
            shape_mismatches.append(
                f"{k}: checkpoint {tuple(loaded_tensor.shape)} vs model {tuple(expected_tensor.shape)}"
            )
    if shape_mismatches:
        raise RuntimeError(
            f"Checkpoint shape mismatch for '{resolved_ckpt}': {shape_mismatches}"
        )

    model.load_state_dict(filtered_sd, strict=True)
    model._weights_loaded = True

    return {
        "strict_load_ok": True,
        "checkpoint_path": resolved_ckpt,
        "num_checkpoint_keys": len(raw_obj),
        "num_loaded_keys": len(filtered_sd),
        "stripped_buffers": stripped_buffers,
        "model_class": type(model).__name__,
        "fusion_mode": ckpt_fusion_mode,
        "text_proj_dim": arch_info["text_proj_dim"] if ckpt_fusion_mode == "gated_mlp" else None,
        "morpho_proj_dim": arch_info["morpho_proj_dim"] if ckpt_fusion_mode == "gated_mlp" else None,
        "classifier_in_features": int(model.classifier.in_features),
        "classifier_out_features": int(model.classifier.out_features),
        "meta_sidecar": sidecar,
    }


def _tokenize_pair_batch(
    tokenizer: Any,
    claims: List[str],
    evidences: List[str],
    max_length: int,
) -> Dict[str, torch.Tensor]:
    try:
        return tokenizer(
            claims,
            evidences,
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
    except TypeError:
        return tokenizer(
            claims,
            evidences,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )


def _extract_cached_cls_embeddings(
    model: Any,
    tokenizer: Any,
    pairs: List[Dict[str, Any]],
    batch_size: int = 16,
    max_length: int = 256,
) -> torch.Tensor:
    if not pairs:
        hidden_dim = int(getattr(model, "hidden_dim", 768))
        return torch.empty((0, hidden_dim), dtype=torch.float32)

    model.eval()
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")

    cls_chunks: List[torch.Tensor] = []
    step = max(1, int(batch_size))
    with torch.no_grad():
        for start in range(0, len(pairs), step):
            chunk = pairs[start : start + step]
            claims = [str(p.get("claim", "")) for p in chunk]
            evidences = [str(p.get("evidence", "")) for p in chunk]
            enc = _tokenize_pair_batch(tokenizer, claims, evidences, max_length=max_length)
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)

            outputs = model.encoder(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden = (
                outputs.last_hidden_state
                if hasattr(outputs, "last_hidden_state")
                else outputs[0]
            )
            cls_chunks.append(last_hidden[:, 0, :].detach().cpu())

    return torch.cat(cls_chunks, dim=0)


def _build_retrieved_evidence_lists(pairs: List[Dict[str, Any]]) -> List[List[str]]:
    retrieved: List[List[str]] = []
    for p in pairs:
        if p.get("retrieved_evidence"):
            ret_ev = [str(s).strip() for s in p["retrieved_evidence"] if str(s).strip()]
        else:
            ev_str = str(p.get("evidence", "")).strip()
            if ev_str:
                sents = _extract_sentences(ev_str)
                ret_ev = list(dict.fromkeys([ev_str] + sents))
            else:
                ret_ev = []
        retrieved.append(ret_ev)
    return retrieved


def _compute_ablation_mode_metrics(
    logits: torch.Tensor,
    test_pairs: List[Dict[str, Any]],
    mask_indices: List[int],
    retrieved_evidence: List[List[str]],
) -> Dict[str, Any]:
    probs = torch.softmax(logits, dim=-1)
    pred_ids = [int(x) for x in logits.argmax(dim=-1).tolist()]
    pred_labels = [ID2LABEL[pid] for pid in pred_ids]

    gold_labels = [normalize_label(p.get("label", "NOT_ENOUGH_INFO")) for p in test_pairs]
    gold_ids = [LABEL2ID[lbl] for lbl in gold_labels]

    cm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    for g_id, p_id in zip(gold_ids, pred_ids):
        cm[g_id][p_id] += 1

    n = len(test_pairs)
    correct = sum(cm[i][i] for i in range(3))
    accuracy = (correct / n) * 100.0 if n > 0 else 0.0

    per_class: Dict[str, Dict[str, Any]] = {}
    f1_values: List[float] = []
    for c_idx, c_name in enumerate(CLASS_NAMES):
        tp = cm[c_idx][c_idx]
        fp = sum(cm[r][c_idx] for r in range(3) if r != c_idx)
        fn = sum(cm[c_idx][c] for c in range(3) if c != c_idx)
        support = sum(cm[c_idx])
        prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[c_name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": int(support),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
        }
        f1_values.append(f1)

    macro_f1 = sum(f1_values) / len(f1_values) if f1_values else 0.0
    hard_nei_f1 = per_class["NOT_ENOUGH_INFO"]["f1"]

    unique_ids = [f"{idx}__{p.get('id', idx)}" for idx, p in enumerate(test_pairs)]
    preds_for_fever = [
        {"id": uid, "label": lbl} for uid, lbl in zip(unique_ids, pred_labels)
    ]
    gold_for_fever = [
        {
            "id": uid,
            "label": normalize_label(p.get("label", "NOT_ENOUGH_INFO")),
            "evidence_sentences": p.get("evidence_sentences", []),
        }
        for uid, p in zip(unique_ids, test_pairs)
    ]
    fever_metrics = compute_fever_score(preds_for_fever, gold_for_fever, retrieved_evidence)
    strict_fever_score = float(fever_metrics["strict_fever_score"]) * 100.0

    pred_label_counts = {
        c_name: sum(1 for lbl in pred_labels if lbl == c_name) for c_name in CLASS_NAMES
    }

    return {
        "mask_indices": list(mask_indices),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "strict_fever_score": round(strict_fever_score, 4),
        "hard_nei_f1": round(hard_nei_f1, 4),
        "per_class": per_class,
        "per_class_f1": {c_name: per_class[c_name]["f1"] for c_name in CLASS_NAMES},
        "confusion_matrix_labels": list(CLASS_NAMES),
        "confusion_matrix": cm,
        "label_counts_pred": pred_label_counts,
        "predicted_ids": pred_ids,
        "predicted_labels": pred_labels,
        "logits": logits.detach().cpu().tolist(),
        "probabilities": probs.detach().cpu().tolist(),
    }


def compute_dev_calibrated_hybrid_metrics(
    logits: torch.Tensor,
    test_pairs: List[Dict[str, Any]],
    retrieved_evidence: List[List[str]],
    extractor: Optional[MorphologicalAffixExtractor] = None,
    class_bias: Tuple[float, float, float] = (0.0, -0.2, 0.2),
    meta_nei_boost: float = 4.0,
    morpho_refute_boost: float = 0.35,
) -> Dict[str, Any]:
    """
    Applies dev-calibrated class prior logit offsets, meta-NEI disclaimer detection,
    and morphological temporal/numeric contradiction alignment to MorphoNLIVerifier logits.
    Calibration parameters are fixed on data/kazakh_fever_dev.jsonl (zero held-out tuning).
    """
    ext = extractor or MorphologicalAffixExtractor()
    morpho_heuristic = OfflineHeuristicNLIVerifier(extractor=ext) if morpho_refute_boost > 0.0 else None

    adjusted_logits = logits.detach().cpu().clone().to(torch.float32)
    bias_tensor = torch.tensor(list(class_bias), dtype=adjusted_logits.dtype)
    adjusted_logits = adjusted_logits + bias_tensor.unsqueeze(0)

    meta_nei_adjusted = 0
    morpho_refute_adjusted = 0
    for idx, pair in enumerate(test_pairs):
        claim = str(pair.get("claim", ""))
        evidence = str(pair.get("evidence", ""))
        if ext.has_meta_nei_marker(claim):
            adjusted_logits[idx, 2] += float(meta_nei_boost)
            meta_nei_adjusted += 1
        elif morpho_heuristic is not None and morpho_refute_boost > 0.0:
            feats = ext.extract_features(claim, evidence)
            if (feats[3] > 0.0 or feats[4] > 0.0) and morpho_heuristic.predict_pair(
                claim, evidence
            ).get("label") in ("REFUTES", "REFUTED"):
                adjusted_logits[idx, 1] += float(morpho_refute_boost)
                morpho_refute_adjusted += 1

    hybrid_metrics = _compute_ablation_mode_metrics(
        logits=adjusted_logits,
        test_pairs=test_pairs,
        mask_indices=[],
        retrieved_evidence=retrieved_evidence,
    )
    hybrid_metrics["class_bias"] = list(class_bias)
    hybrid_metrics["meta_nei_boost"] = float(meta_nei_boost)
    hybrid_metrics["morpho_refute_boost"] = float(morpho_refute_boost)
    hybrid_metrics["meta_nei_adjusted_count"] = int(meta_nei_adjusted)
    hybrid_metrics["morpho_refute_adjusted_count"] = int(morpho_refute_adjusted)
    hybrid_metrics["calibration_split"] = "dev"
    return hybrid_metrics


def _format_ablation_table_lines(
    mode_order: List[str],
    results_map: Dict[str, Dict[str, Any]],
    full_baseline: Optional[Dict[str, Any]] = None,
) -> List[str]:
    lines = [
        "| Configuration | Masked Feature Indices | Accuracy (%) | Macro-F1 (%) | Strict FEVER (%) | Hard NEI F1 (%) | Delta Acc | Delta Macro-F1 | Delta NEI F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if full_baseline is not None:
        lines.append(
            f"| Ours (Full Morpho Cross-Encoder) [baseline] | `none` | {full_baseline['accuracy']:.2f} | "
            f"{full_baseline['macro_f1']:.2f} | {full_baseline['strict_fever_score']:.2f} | "
            f"{full_baseline['hard_nei_f1']:.2f} | +0.00 | +0.00 | +0.00 |"
        )
    for mode_name in mode_order:
        res = results_map[mode_name]
        delta = res["delta_vs_full"]
        mask_str = ", ".join(str(i) for i in res["mask_indices"]) if res["mask_indices"] else "none"
        lines.append(
            f"| {mode_name} | `{mask_str}` | {res['accuracy']:.2f} | {res['macro_f1']:.2f} | "
            f"{res['strict_fever_score']:.2f} | {res['hard_nei_f1']:.2f} | "
            f"{delta['accuracy']:+.2f} | {delta['macro_f1']:+.2f} | {delta['hard_nei_f1']:+.2f} |"
        )
    return lines


def render_fever_checkpoint_markdown(payload: Dict[str, Any]) -> str:
    """Renders an emoji-free Markdown evaluation report for Kazakh-FEVER checkpoint ablation."""
    full_name = "Ours (Full Morpho Cross-Encoder)"
    full_res = payload["ablation_results"][full_name]
    text_only_name = "Text-Only (Zero Morpho Features)"
    text_only_res = payload["ablation_results"][text_only_name]
    ckpt_ver = payload.get("checkpoint_verification", {})
    audit = payload.get("upstream_ablation_index_audit", UPSTREAM_ABLATION_INDEX_AUDIT)

    lines = [
        "# Kazakh-FEVER Checkpoint Evaluation & 16-D Morphological Ablation Report",
        "",
        f"**Generated:** {payload['generated_at_utc']}",
        f"**Checkpoint:** `{payload['checkpoint_path']}`",
        f"**Backbone:** `{payload['backbone_name']}`",
        f"**Test Set:** `{payload['test_path']}` (N = {payload['n_test']})",
        f"**Knowledge Corpus:** `{payload['corpus_path']}` (articles = {payload['corpus_size']})",
        f"**Evaluation Protocol:** `{payload['evaluation_protocol']}`",
        "",
        "## 1. Checkpoint Verification",
        "",
        f"- **Model Class:** `{ckpt_ver.get('model_class', 'MorphoNLIVerifier')}`",
        f"- **Fusion Mode:** `{ckpt_ver.get('fusion_mode', 'linear')}`",
        f"- **Strict State-Dict Load:** `{ckpt_ver.get('strict_load_ok', False)}`",
        f"- **Checkpoint Keys Loaded:** {ckpt_ver.get('num_loaded_keys', 'N/A')} (source keys: {ckpt_ver.get('num_checkpoint_keys', 'N/A')})",
        f"- **Stripped Non-Parameter Buffers:** `{ckpt_ver.get('stripped_buffers', [])}`",
        f"- **Classifier Head Shape:** `({ckpt_ver.get('classifier_out_features', 3)}, {ckpt_ver.get('classifier_in_features', 784)})`",
        f"- **Gold Label Distribution:** `SUPPORTED={payload['gold_label_counts']['SUPPORTED']}`, `REFUTES={payload['gold_label_counts']['REFUTES']}`, `NOT_ENOUGH_INFO={payload['gold_label_counts']['NOT_ENOUGH_INFO']}`",
        "",
        "## 2. 16-D Morphological Feature Ablation Study",
        "",
    ]
    lines.extend(_format_ablation_table_lines(payload["ablation_order"], payload["ablation_results"]))

    corrected_order = payload.get("corrected_ablation_order", [])
    corrected_map = payload.get("corrected_ablations", {})
    if corrected_order and corrected_map:
        lines.extend([
            "",
            "## 3. Corrected Semantic 16-D Morphological Ablation Study",
            "",
            "Evaluates true semantic feature groups from `MorphologicalAffixExtractor.extract_features()` (dims `0..15`) relative to `Ours (Full Morpho Cross-Encoder)`.",
            "",
        ])
        lines.extend(_format_ablation_table_lines(corrected_order, corrected_map, full_baseline=full_res))

    lines.extend([
        "",
        "## 4. Upstream Ablation Index Audit",
        "",
        f"- **Source:** `{audit.get('source_file', '')}` lines `{audit.get('source_lines', '')}`",
        f"- **Remediation Status:** `remediated={bool(audit.get('remediated', False))}` ({audit.get('remediation_date', 'N/A')})",
        f"- **Finding:** {audit.get('summary', '')}",
        "",
        "| Upstream Mode | Historical Upstream Mask | Corrected Mode | True Semantic Mask | Historical Discrepancy |",
        "|---|---|---|---|---|",
    ])
    for item in audit.get("discrepancies", []):
        up_m = ", ".join(str(i) for i in item["upstream_mask_indices"])
        cor_m = ", ".join(str(i) for i in item["corrected_mask_indices"])
        lines.append(
            f"| {item['upstream_mode']} | `{up_m}` | {item['corrected_mode']} | `{cor_m}` | {item['issue']} |"
        )

    lines.extend([
        "",
        "## 5. Per-Class Metrics (Full Model vs Text-Only)",
        "",
        "| Class | Support | Full Precision (%) | Full Recall (%) | Full F1 (%) | Text-Only F1 (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for c_name in CLASS_NAMES:
        fc = full_res["per_class"][c_name]
        tc = text_only_res["per_class"][c_name]
        lines.append(
            f"| {c_name} | {fc['support']} | {fc['precision']:.2f} | {fc['recall']:.2f} | {fc['f1']:.2f} | {tc['f1']:.2f} |"
        )

    def _cm_lines(title: str, cm: List[List[int]]) -> List[str]:
        out = [
            f"### {title}",
            "",
            "| Gold \\ Predicted | SUPPORTED (0) | REFUTES (1) | NOT_ENOUGH_INFO (2) |",
            "|---|---:|---:|---:|",
        ]
        for idx, c_name in enumerate(CLASS_NAMES):
            row = cm[idx]
            out.append(f"| {c_name} ({idx}) | {row[0]} | {row[1]} | {row[2]} |")
        out.append("")
        return out

    lines.extend(["", "## 6. Confusion Matrices", ""])
    lines.extend(_cm_lines("6.1 Ours (Full Morpho Cross-Encoder)", full_res["confusion_matrix"]))
    lines.extend(_cm_lines("6.2 Text-Only (Zero Morpho Features)", text_only_res["confusion_matrix"]))

    hybrid_res = payload.get("hybrid_calibrated_metrics")
    if isinstance(hybrid_res, dict) and hybrid_res:
        lines.extend([
            "## 7. Dev-Calibrated Hybrid Evaluation vs. Raw Neural",
            "",
            f"Calibration fixed on `{hybrid_res.get('calibration_split', 'dev')}` split "
            f"(`class_bias={hybrid_res.get('class_bias')}`, "
            f"`meta_nei_adjusted={hybrid_res.get('meta_nei_adjusted_count', 0)}`, "
            f"`morpho_refute_adjusted={hybrid_res.get('morpho_refute_adjusted_count', 0)}`).",
            "",
            "| Model Variant | Accuracy (%) | Macro-F1 (%) | Strict FEVER (%) | Hard NEI F1 (%) |",
            "|---|---:|---:|---:|---:|",
            f"| Raw Neural (Full Morpho Cross-Encoder) | {full_res['accuracy']:.2f} | "
            f"{full_res['macro_f1']:.2f} | {full_res['strict_fever_score']:.2f} | {full_res['hard_nei_f1']:.2f} |",
            f"| Dev-Calibrated Hybrid (Neural + Morpho Guards) | {hybrid_res['accuracy']:.2f} | "
            f"{hybrid_res['macro_f1']:.2f} | {hybrid_res['strict_fever_score']:.2f} | {hybrid_res['hard_nei_f1']:.2f} |",
            "",
        ])

    lines.extend([
        "## 8. Methodology Notes",
        "",
        "- Evidence pairing reuses `scripts.train_nli_verifier.prepare_nli_pairs`: gold `evidence_sentences` are supplied for `SUPPORTED`/`REFUTES` claims and the most lexically overlapping corpus sentence serves as hard distractor evidence for `NOT_ENOUGH_INFO` claims.",
        "- Transformer `[CLS]` embeddings (`h_cls`) are computed once per test claim-evidence pair under `model.eval()` and `torch.no_grad()`, then passed with each cloned/masked 16-D morphological vector into `model.forward(h_cls=..., morpho_features=...)` (supporting both `linear` and `gated_mlp` fusion heads).",
        "- Strict FEVER scoring reuses `scripts.run_verification_benchmark.compute_fever_score`.",
        "",
    ])
    return "\n".join(lines)


def _run_ablation_suite(
    h_cls_dev: torch.Tensor,
    base_morpho: torch.Tensor,
    classifier: Any,
    test_pairs: List[Dict[str, Any]],
    retrieved_evidence: List[List[str]],
    mode_specs: List[Tuple[str, List[int]]],
    full_metrics: Optional[Dict[str, Any]] = None,
    model: Optional[Any] = None,
) -> Tuple[List[str], Dict[str, Dict[str, Any]]]:
    suite_results: Dict[str, Dict[str, Any]] = {}
    suite_order: List[str] = []
    clf_device = h_cls_dev.device

    with torch.no_grad():
        for mode_name, mask_indices in mode_specs:
            suite_order.append(mode_name)
            masked_morpho = base_morpho.clone()
            if mask_indices:
                masked_morpho[:, mask_indices] = 0.0
            if model is not None:
                logits = model.forward(
                    h_cls=h_cls_dev,
                    morpho_features=masked_morpho.to(clf_device),
                ).detach().cpu()
            else:
                fused = torch.cat([h_cls_dev, masked_morpho.to(clf_device)], dim=-1)
                logits = classifier(fused).detach().cpu()
            suite_results[mode_name] = _compute_ablation_mode_metrics(
                logits=logits,
                test_pairs=test_pairs,
                mask_indices=mask_indices,
                retrieved_evidence=retrieved_evidence,
            )

    baseline = full_metrics
    if baseline is None and "Ours (Full Morpho Cross-Encoder)" in suite_results:
        baseline = suite_results["Ours (Full Morpho Cross-Encoder)"]
    if baseline is not None:
        for mode_name in suite_order:
            mode_res = suite_results[mode_name]
            mode_res["delta_vs_full"] = {
                "accuracy": round(mode_res["accuracy"] - baseline["accuracy"], 4),
                "macro_f1": round(mode_res["macro_f1"] - baseline["macro_f1"], 4),
                "strict_fever_score": round(
                    mode_res["strict_fever_score"] - baseline["strict_fever_score"], 4
                ),
                "hard_nei_f1": round(mode_res["hard_nei_f1"] - baseline["hard_nei_f1"], 4),
            }
    return suite_order, suite_results


def _resolve_backbone_config_source(
    backbone_name: Optional[str],
    sidecar: Mapping[str, Any],
) -> Tuple[str, str]:
    """Resolves (config_source_for_hf, reported_backbone_name) honoring 'auto' and sidecar local_config_dir."""
    if not backbone_name or str(backbone_name).strip().lower() == "auto":
        sidecar_backbone = sidecar.get("backbone_name") or sidecar.get("backbone_name_or_path")
        sidecar_local_dir = sidecar.get("local_config_dir")
        if sidecar_local_dir:
            resolved_local_dir = _resolve_input_path(str(sidecar_local_dir))
            if os.path.isdir(resolved_local_dir):
                reported = str(sidecar_backbone) if sidecar_backbone else resolved_local_dir
                return resolved_local_dir, reported
        if sidecar_backbone:
            return str(sidecar_backbone), str(sidecar_backbone)
        return DEFAULT_BACKBONE_NAME, DEFAULT_BACKBONE_NAME

    explicit = str(backbone_name)
    if not os.path.exists(explicit):
        alt_dir = _resolve_input_path(explicit)
        if os.path.isdir(alt_dir):
            return alt_dir, explicit
    return explicit, explicit


def evaluate_fever_checkpoint(
    checkpoint_path: Optional[str] = None,
    test_path: str = DEFAULT_TEST_PATH,
    corpus_path: str = DEFAULT_CORPUS_PATH,
    backbone_name: str = "auto",
    output_json_path: str = DEFAULT_OUTPUT_JSON_PATH,
    output_report_path: str = DEFAULT_OUTPUT_REPORT_PATH,
    batch_size: int = 16,
    max_length: int = 256,
    model_override: Optional[Any] = None,
    tokenizer_override: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Evaluates a MorphoNLIVerifier checkpoint and 16-D morphological feature ablations
    on Kazakh-FEVER test pairs using cached [CLS] embeddings.
    """
    if checkpoint_path is None and model_override is None:
        checkpoint_path = DEFAULT_CHECKPOINT_PATH

    resolved_test = _resolve_input_path(test_path)
    if not os.path.isfile(resolved_test):
        raise FileNotFoundError(f"Test dataset not found: {test_path} ({resolved_test})")

    resolved_corpus = _resolve_input_path(corpus_path)
    if not os.path.isfile(resolved_corpus):
        raise FileNotFoundError(f"Knowledge corpus not found: {corpus_path} ({resolved_corpus})")

    corpus_records = _load_jsonl(resolved_corpus)
    corpus_map = {
        str(r.get("title", "")): str(r.get("text", ""))
        for r in corpus_records
        if "title" in r and "text" in r
    }
    test_claims = _load_jsonl(resolved_test)
    if not test_claims:
        raise ValueError(f"No valid JSONL claims loaded from '{resolved_test}'.")
    test_pairs = prepare_nli_pairs(test_claims, corpus_map)
    if not test_pairs:
        raise ValueError(f"No valid evaluation pairs prepared from '{resolved_test}'.")

    sidecar = _load_checkpoint_sidecar_meta(checkpoint_path) if checkpoint_path is not None else {}
    config_source, effective_backbone_name = _resolve_backbone_config_source(backbone_name, sidecar)

    if model_override is None:
        from transformers import AutoConfig, AutoModel

        raw_sd, _ = _load_raw_checkpoint_state_dict(str(checkpoint_path))
        arch_info = _inspect_checkpoint_architecture(raw_sd, sidecar)

        cfg = _load_from_pretrained_cache_first(
            AutoConfig, config_source, prefer_local=bool(checkpoint_path)
        )
        encoder = AutoModel.from_config(cfg)
        enc_hidden_dim = int(
            getattr(getattr(encoder, "config", None), "hidden_size", arch_info["hidden_dim"])
        )
        model = MorphoNLIVerifier(
            hidden_dim=enc_hidden_dim,
            morpho_dim=arch_info["morpho_dim"],
            num_classes=arch_info["num_classes"],
            dropout_prob=0.0,
            backbone_name_or_path=None,
            fusion_mode=arch_info["fusion_mode"],
            text_proj_dim=arch_info["text_proj_dim"],
            morpho_proj_dim=arch_info["morpho_proj_dim"],
            encoder=encoder,
        )
        if hasattr(model, "float"):
            model = model.float()
        ckpt_meta = load_morpho_verifier_checkpoint(model, str(checkpoint_path))
    else:
        model = model_override
        if checkpoint_path is not None:
            ckpt_meta = load_morpho_verifier_checkpoint(model, checkpoint_path)
        else:
            ckpt_meta = {
                "strict_load_ok": False,
                "checkpoint_path": "",
                "num_checkpoint_keys": len(model.state_dict()) if hasattr(model, "state_dict") else 0,
                "num_loaded_keys": len(model.state_dict()) if hasattr(model, "state_dict") else 0,
                "stripped_buffers": [],
                "model_class": type(model).__name__,
                "fusion_mode": getattr(model, "fusion_mode", "linear"),
                "classifier_in_features": int(model.classifier.in_features),
                "classifier_out_features": int(model.classifier.out_features),
                "meta_sidecar": {},
            }

    if tokenizer_override is not None:
        tokenizer = tokenizer_override
    else:
        from transformers import AutoTokenizer

        tokenizer = _load_from_pretrained_cache_first(
            AutoTokenizer, config_source, prefer_local=bool(checkpoint_path)
        )

    model.eval()

    extractor = MorphologicalAffixExtractor()
    base_morpho = torch.tensor(
        [
            extractor.extract_features(p.get("claim", ""), p.get("evidence", ""))
            for p in test_pairs
        ],
        dtype=torch.float32,
    )

    h_cls = _extract_cached_cls_embeddings(
        model=model,
        tokenizer=tokenizer,
        pairs=test_pairs,
        batch_size=batch_size,
        max_length=max_length,
    )

    retrieved_evidence = _build_retrieved_evidence_lists(test_pairs)
    if hasattr(model, "classifier") and hasattr(model.classifier, "weight"):
        clf_device = model.classifier.weight.device
    else:
        try:
            clf_device = next(model.parameters()).device
        except StopIteration:
            clf_device = torch.device("cpu")
    h_cls_dev = h_cls.to(clf_device)

    ablation_order, ablation_results = _run_ablation_suite(
        h_cls_dev=h_cls_dev,
        base_morpho=base_morpho,
        classifier=model.classifier,
        test_pairs=test_pairs,
        retrieved_evidence=retrieved_evidence,
        mode_specs=CANONICAL_ABLATION_MODES,
        model=model,
    )
    full_metrics = ablation_results["Ours (Full Morpho Cross-Encoder)"]
    full_logits = torch.tensor(full_metrics["logits"], dtype=torch.float32)
    hybrid_calibrated_metrics = compute_dev_calibrated_hybrid_metrics(
        logits=full_logits,
        test_pairs=test_pairs,
        retrieved_evidence=retrieved_evidence,
        extractor=extractor,
    )
    corrected_ablation_order, corrected_ablations = _run_ablation_suite(
        h_cls_dev=h_cls_dev,
        base_morpho=base_morpho,
        classifier=model.classifier,
        test_pairs=test_pairs,
        retrieved_evidence=retrieved_evidence,
        mode_specs=CORRECTED_ABLATION_MODES,
        full_metrics=full_metrics,
        model=model,
    )

    gold_labels = [normalize_label(p.get("label", "NOT_ENOUGH_INFO")) for p in test_pairs]
    gold_label_counts = {
        c_name: sum(1 for lbl in gold_labels if lbl == c_name) for c_name in CLASS_NAMES
    }

    payload: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_path": ckpt_meta.get("checkpoint_path") or (checkpoint_path or ""),
        "test_path": resolved_test,
        "corpus_path": resolved_corpus,
        "backbone_name": effective_backbone_name,
        "n_test": len(test_pairs),
        "corpus_size": len(corpus_map),
        "batch_size": int(batch_size),
        "max_length": int(max_length),
        "evaluation_protocol": "oracle_gold_evidence_plus_hard_nei_distractor",
        "gold_label_counts": gold_label_counts,
        "checkpoint_verification": ckpt_meta,
        "ablation_order": ablation_order,
        "corrected_ablation_order": corrected_ablation_order,
        "full_model_metrics": {
            "accuracy": full_metrics["accuracy"],
            "macro_f1": full_metrics["macro_f1"],
            "strict_fever_score": full_metrics["strict_fever_score"],
            "hard_nei_f1": full_metrics["hard_nei_f1"],
            "per_class_f1": full_metrics["per_class_f1"],
            "confusion_matrix": full_metrics["confusion_matrix"],
        },
        "hybrid_calibrated_metrics": {
            "accuracy": hybrid_calibrated_metrics["accuracy"],
            "macro_f1": hybrid_calibrated_metrics["macro_f1"],
            "strict_fever_score": hybrid_calibrated_metrics["strict_fever_score"],
            "hard_nei_f1": hybrid_calibrated_metrics["hard_nei_f1"],
            "per_class_f1": hybrid_calibrated_metrics["per_class_f1"],
            "confusion_matrix": hybrid_calibrated_metrics["confusion_matrix"],
            "class_bias": hybrid_calibrated_metrics["class_bias"],
            "meta_nei_boost": hybrid_calibrated_metrics["meta_nei_boost"],
            "morpho_refute_boost": hybrid_calibrated_metrics["morpho_refute_boost"],
            "meta_nei_adjusted_count": hybrid_calibrated_metrics["meta_nei_adjusted_count"],
            "morpho_refute_adjusted_count": hybrid_calibrated_metrics["morpho_refute_adjusted_count"],
            "calibration_split": hybrid_calibrated_metrics["calibration_split"],
        },
        "ablation_results": ablation_results,
        "ablations": ablation_results,
        "corrected_ablations": corrected_ablations,
        "upstream_ablation_index_audit": UPSTREAM_ABLATION_INDEX_AUDIT,
    }

    if output_json_path:
        out_json = _resolve_output_path(output_json_path)
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    if output_report_path:
        out_md = _resolve_output_path(output_report_path)
        os.makedirs(os.path.dirname(os.path.abspath(out_md)), exist_ok=True)
        md_text = render_fever_checkpoint_markdown(payload)
        with open(out_md, "w", encoding="utf-8") as f:
            f.write(md_text)

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate trained MorphoNLIVerifier checkpoint and 16-D ablations on Kazakh-FEVER."
    )
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--test-path", type=str, default=DEFAULT_TEST_PATH)
    parser.add_argument("--corpus-path", type=str, default=DEFAULT_CORPUS_PATH)
    parser.add_argument("--backbone", type=str, default="auto")
    parser.add_argument("--output-json", type=str, default=DEFAULT_OUTPUT_JSON_PATH)
    parser.add_argument("--output-report", type=str, default=DEFAULT_OUTPUT_REPORT_PATH)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()

    res = evaluate_fever_checkpoint(
        checkpoint_path=args.checkpoint,
        test_path=args.test_path,
        corpus_path=args.corpus_path,
        backbone_name=args.backbone,
        output_json_path=args.output_json,
        output_report_path=args.output_report,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
    full = res["full_model_metrics"]
    print(
        f"Evaluated N={res['n_test']} claims | Full Model: "
        f"Acc={full['accuracy']:.2f}%, Macro-F1={full['macro_f1']:.2f}%, "
        f"Strict FEVER={full['strict_fever_score']:.2f}%, Hard NEI F1={full['hard_nei_f1']:.2f}%"
    )


if __name__ == "__main__":
    main()
