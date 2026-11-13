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

from models.morpho_nli_verifier import MorphoNLIVerifier, MorphologicalAffixExtractor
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


def _is_default_checkpoint_path(path: Optional[str]) -> bool:
    if not path:
        return True
    norm = os.path.normpath(path)
    return norm == os.path.normpath(DEFAULT_CHECKPOINT_PATH) or os.path.abspath(
        _resolve_input_path(path)
    ) == os.path.abspath(os.path.join(PROJECT_ROOT, DEFAULT_CHECKPOINT_PATH))


def load_morpho_verifier_checkpoint(model: Any, checkpoint_path: str) -> Dict[str, Any]:
    """
    Loads a PyTorch state_dict into MorphoNLIVerifier with strict key & shape verification.

    Allows only non-parameter `encoder.embeddings.position_ids` buffer differences
    across transformers versions; fails loudly on any missing or unexpected learned weight
    or shape mismatch.
    """
    if model is None:
        raise ValueError("Target model instance must not be None.")
    if getattr(model, "encoder", None) is None:
        raise RuntimeError(
            "MorphoNLIVerifier.encoder is None; transformer backbone failed to initialize."
        )
    if getattr(model, "classifier", None) is None:
        raise RuntimeError("MorphoNLIVerifier.classifier is None.")

    resolved_ckpt = _resolve_input_path(checkpoint_path)
    if not os.path.isfile(resolved_ckpt):
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path} ({resolved_ckpt})")

    raw_obj = torch.load(resolved_ckpt, map_location="cpu", weights_only=True)
    if not isinstance(raw_obj, Mapping) or len(raw_obj) == 0:
        raise ValueError(
            f"Checkpoint '{resolved_ckpt}' must contain a non-empty state_dict mapping."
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

    return {
        "strict_load_ok": True,
        "checkpoint_path": resolved_ckpt,
        "num_checkpoint_keys": len(raw_obj),
        "num_loaded_keys": len(filtered_sd),
        "stripped_buffers": stripped_buffers,
        "model_class": type(model).__name__,
        "classifier_in_features": int(model.classifier.in_features),
        "classifier_out_features": int(model.classifier.out_features),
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


def render_fever_checkpoint_markdown(payload: Dict[str, Any]) -> str:
    """Renders an emoji-free Markdown evaluation report for Kazakh-FEVER checkpoint ablation."""
    full_name = "Ours (Full Morpho Cross-Encoder)"
    full_res = payload["ablation_results"][full_name]
    text_only_name = "Text-Only (Zero Morpho Features)"
    text_only_res = payload["ablation_results"][text_only_name]
    ckpt_ver = payload.get("checkpoint_verification", {})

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
        f"- **Strict State-Dict Load:** `{ckpt_ver.get('strict_load_ok', False)}`",
        f"- **Checkpoint Keys Loaded:** {ckpt_ver.get('num_loaded_keys', 'N/A')} (source keys: {ckpt_ver.get('num_checkpoint_keys', 'N/A')})",
        f"- **Stripped Non-Parameter Buffers:** `{ckpt_ver.get('stripped_buffers', [])}`",
        f"- **Classifier Head Shape:** `({ckpt_ver.get('classifier_out_features', 3)}, {ckpt_ver.get('classifier_in_features', 784)})`",
        f"- **Gold Label Distribution:** `SUPPORTED={payload['gold_label_counts']['SUPPORTED']}`, `REFUTES={payload['gold_label_counts']['REFUTES']}`, `NOT_ENOUGH_INFO={payload['gold_label_counts']['NOT_ENOUGH_INFO']}`",
        "",
        "## 2. 16-D Morphological Feature Ablation Study",
        "",
        "| Configuration | Masked Feature Indices | Accuracy (%) | Macro-F1 (%) | Strict FEVER (%) | Hard NEI F1 (%) | Delta Acc | Delta Macro-F1 | Delta NEI F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for mode_name in payload["ablation_order"]:
        res = payload["ablation_results"][mode_name]
        delta = res["delta_vs_full"]
        mask_str = ", ".join(str(i) for i in res["mask_indices"]) if res["mask_indices"] else "none"
        lines.append(
            f"| {mode_name} | `{mask_str}` | {res['accuracy']:.2f} | {res['macro_f1']:.2f} | "
            f"{res['strict_fever_score']:.2f} | {res['hard_nei_f1']:.2f} | "
            f"{delta['accuracy']:+.2f} | {delta['macro_f1']:+.2f} | {delta['hard_nei_f1']:+.2f} |"
        )

    lines.extend([
        "",
        "## 3. Per-Class Metrics (Full Model vs Text-Only)",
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

    lines.extend(["", "## 4. Confusion Matrices", ""])
    lines.extend(_cm_lines("4.1 Ours (Full Morpho Cross-Encoder)", full_res["confusion_matrix"]))
    lines.extend(_cm_lines("4.2 Text-Only (Zero Morpho Features)", text_only_res["confusion_matrix"]))

    lines.extend([
        "## 5. Methodology Notes",
        "",
        "- Evidence pairing reuses `scripts.train_nli_verifier.prepare_nli_pairs`: gold `evidence_sentences` are supplied for `SUPPORTED`/`REFUTES` claims and the most lexically overlapping corpus sentence serves as hard distractor evidence for `NOT_ENOUGH_INFO` claims.",
        "- Transformer `[CLS]` embeddings (`h_cls`) are computed once per test claim-evidence pair under `model.eval()` and `torch.no_grad()`, then concatenated with each cloned/masked 16-D morphological vector before passing through `model.classifier`.",
        "- Strict FEVER scoring reuses `scripts.run_verification_benchmark.compute_fever_score`.",
        "",
    ])
    return "\n".join(lines)


def evaluate_fever_checkpoint(
    checkpoint_path: str = DEFAULT_CHECKPOINT_PATH,
    test_path: str = DEFAULT_TEST_PATH,
    corpus_path: str = DEFAULT_CORPUS_PATH,
    backbone_name: str = DEFAULT_BACKBONE_NAME,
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

    if model_override is None:
        model = MorphoNLIVerifier(
            hidden_dim=768,
            morpho_dim=16,
            num_classes=3,
            dropout_prob=0.0,
            backbone_name_or_path=backbone_name,
        )
        if model.encoder is None:
            try:
                from transformers import AutoConfig, AutoModel

                cfg = AutoConfig.from_pretrained(backbone_name)
                model.encoder = AutoModel.from_config(cfg)
                if int(cfg.hidden_size) != int(model.hidden_dim):
                    model.hidden_dim = int(cfg.hidden_size)
                    model.classifier = torch.nn.Linear(
                        model.hidden_dim + model.morpho_dim, model.num_classes
                    )
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to initialize transformer encoder from '{backbone_name}': {exc}"
                ) from exc
        ckpt_meta = load_morpho_verifier_checkpoint(model, checkpoint_path)
    else:
        model = model_override
        if checkpoint_path and not _is_default_checkpoint_path(checkpoint_path):
            ckpt_meta = load_morpho_verifier_checkpoint(model, checkpoint_path)
        else:
            ckpt_meta = {
                "strict_load_ok": False,
                "checkpoint_path": checkpoint_path or "",
                "num_checkpoint_keys": len(model.state_dict()) if hasattr(model, "state_dict") else 0,
                "num_loaded_keys": len(model.state_dict()) if hasattr(model, "state_dict") else 0,
                "stripped_buffers": [],
                "model_class": type(model).__name__,
                "classifier_in_features": int(model.classifier.in_features),
                "classifier_out_features": int(model.classifier.out_features),
            }

    if tokenizer_override is not None:
        tokenizer = tokenizer_override
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(backbone_name)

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
    clf_device = model.classifier.weight.device
    h_cls_dev = h_cls.to(clf_device)

    ablation_results: Dict[str, Dict[str, Any]] = {}
    ablation_order: List[str] = []

    with torch.no_grad():
        for mode_name, mask_indices in CANONICAL_ABLATION_MODES:
            ablation_order.append(mode_name)
            masked_morpho = base_morpho.clone()
            if mask_indices:
                masked_morpho[:, mask_indices] = 0.0
            fused = torch.cat([h_cls_dev, masked_morpho.to(clf_device)], dim=-1)
            logits = model.classifier(fused).detach().cpu()
            ablation_results[mode_name] = _compute_ablation_mode_metrics(
                logits=logits,
                test_pairs=test_pairs,
                mask_indices=mask_indices,
                retrieved_evidence=retrieved_evidence,
            )

    full_mode_name = "Ours (Full Morpho Cross-Encoder)"
    full_metrics = ablation_results[full_mode_name]
    for mode_name in ablation_order:
        mode_res = ablation_results[mode_name]
        mode_res["delta_vs_full"] = {
            "accuracy": round(mode_res["accuracy"] - full_metrics["accuracy"], 4),
            "macro_f1": round(mode_res["macro_f1"] - full_metrics["macro_f1"], 4),
            "strict_fever_score": round(
                mode_res["strict_fever_score"] - full_metrics["strict_fever_score"], 4
            ),
            "hard_nei_f1": round(mode_res["hard_nei_f1"] - full_metrics["hard_nei_f1"], 4),
        }

    gold_labels = [normalize_label(p.get("label", "NOT_ENOUGH_INFO")) for p in test_pairs]
    gold_label_counts = {
        c_name: sum(1 for lbl in gold_labels if lbl == c_name) for c_name in CLASS_NAMES
    }

    payload: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_path": ckpt_meta.get("checkpoint_path") or checkpoint_path,
        "test_path": resolved_test,
        "corpus_path": resolved_corpus,
        "backbone_name": backbone_name,
        "n_test": len(test_pairs),
        "corpus_size": len(corpus_map),
        "batch_size": int(batch_size),
        "max_length": int(max_length),
        "evaluation_protocol": "oracle_gold_evidence_plus_hard_nei_distractor",
        "gold_label_counts": gold_label_counts,
        "checkpoint_verification": ckpt_meta,
        "ablation_order": ablation_order,
        "full_model_metrics": {
            "accuracy": full_metrics["accuracy"],
            "macro_f1": full_metrics["macro_f1"],
            "strict_fever_score": full_metrics["strict_fever_score"],
            "hard_nei_f1": full_metrics["hard_nei_f1"],
            "per_class_f1": full_metrics["per_class_f1"],
            "confusion_matrix": full_metrics["confusion_matrix"],
        },
        "ablation_results": ablation_results,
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
    parser.add_argument("--backbone", type=str, default=DEFAULT_BACKBONE_NAME)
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
