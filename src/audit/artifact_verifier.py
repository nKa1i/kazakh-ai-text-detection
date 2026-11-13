# -*- coding: utf-8 -*-
"""
src/audit/artifact_verifier.py: Deterministic verifier for model checkpoints,
dataset splits, heuristic regex marker leakage, and ThreadsSentinel lexicon promotions.
Operates using Python's standard library without requiring PyTorch (`torch`).
"""

import csv
import json
import os
import pickletools
import re
import zipfile
from collections import Counter
from typing import Any, Dict, List

from models.heuristic_detector import OfflineHeuristicDetector
from src.auto_fst.guard import RESERVED_NATIVE_ROOTS

_WORD_RE = re.compile(r"[а-яёәіңғүұқөһА-ЯЁӘІҢҒҮҰҚӨҺa-zA-Z0-9]+", re.UNICODE)

# Standard native Kazakh lexical roots that were not yet in RESERVED_NATIVE_ROOTS
# when Track 1 (ThreadsSentinel) was run on live Threads comments.
NATIVE_KAZAKH_DIAGNOSTIC_STEMS = {
    "жиіркеніш",
    "мазақ",
    "ниет",
    "сөйле",
    "сөйлеу",
    "қайнат",
    "қалдыр",
    "қонақ",
}


def inspect_model_artifacts(root_dir: str) -> Dict[str, Any]:
    """
    Checks ONNX detector weight paths and inspects PyTorch `.pt` archives via
    standard-library `zipfile` and `pickletools` (no `torch` dependency).
    """
    onnx_rel_paths = [
        "models/weights/model_quantized.onnx",
        "models/weights/model.onnx",
        "hf_space/models/weights/model_quantized.onnx",
    ]
    onnx_status: Dict[str, Dict[str, Any]] = {}
    any_onnx_exists = False
    for rel_path in onnx_rel_paths:
        abs_path = os.path.join(root_dir, rel_path)
        exists = os.path.isfile(abs_path)
        if exists:
            any_onnx_exists = True
        onnx_status[rel_path] = {
            "exists": exists,
            "size_bytes": os.path.getsize(abs_path) if exists else 0,
        }

    pt_rel_paths = [
        "models/weights/dual_stream_best.pt",
        "output/best_ours_morpho_verifier.pt",
        "kaggle_runner/output/output/best_ours_morpho_verifier.pt",
    ]
    pt_status: Dict[str, Dict[str, Any]] = {}
    for rel_path in pt_rel_paths:
        abs_path = os.path.join(root_dir, rel_path)
        if not os.path.isfile(abs_path):
            pt_status[rel_path] = {"exists": False, "size_bytes": 0}
            continue

        size_bytes = os.path.getsize(abs_path)
        tensor_keys: List[str] = []
        try:
            with zipfile.ZipFile(abs_path, "r") as zf:
                pkl_names = [n for n in zf.namelist() if n.endswith("data.pkl")]
                if pkl_names:
                    raw_pkl = zf.read(pkl_names[0])
                    for op, arg, _ in pickletools.genops(raw_pkl):
                        if op.name in ("SHORT_BINUNICODE", "BINUNICODE") and isinstance(arg, str):
                            if "." in arg and (
                                arg.startswith("encoder.")
                                or arg.startswith("classifier.")
                                or arg.startswith("roberta.")
                                or arg.startswith("morph_encoder.")
                                or arg.startswith("gate_fc.")
                                or arg.startswith("projection_head.")
                                or arg.startswith("fst")
                                or arg.startswith("gate")
                                or arg.startswith("supcon")
                                or arg.startswith("morpho")
                            ):
                                tensor_keys.append(arg)
        except (zipfile.BadZipFile, OSError):
            pass

        has_encoder = any(k.startswith("encoder.") or k.startswith("roberta.") for k in tensor_keys)
        has_classifier = any(k.startswith("classifier.") for k in tensor_keys)
        has_dual_stream_gate = any(
            k.startswith("gate")
            or k.startswith("fst_encoder")
            or k.startswith("morph_encoder")
            or k.startswith("supcon")
            or k.startswith("projection_head")
            for k in tensor_keys
        )
        if has_encoder and has_classifier and not has_dual_stream_gate:
            inferred_arch = "MorphoVerifier_SingleStream_NLI"
        elif has_encoder and has_classifier and has_dual_stream_gate:
            inferred_arch = "MorphoContrastiveDetector_DualStream"
        else:
            inferred_arch = "Unknown"

        pt_status[rel_path] = {
            "exists": True,
            "size_bytes": size_bytes,
            "parameter_tensor_count": len(tensor_keys),
            "sample_keys": tensor_keys[:10],
            "has_encoder_weights": has_encoder,
            "has_classifier_weights": has_classifier,
            "has_dual_stream_gate": has_dual_stream_gate,
            "inferred_architecture": inferred_arch,
        }

    return {
        "onnx_weights": onnx_status,
        "onnx_fallback_active_by_default": not any_onnx_exists,
        "pytorch_checkpoints": pt_status,
    }


def _extract_text_and_label(row: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(row, dict):
        return {"text": "", "label": "unknown", "domain": "unspecified"}
    text = str(row.get("text") or row.get("claim") or row.get("passage") or "")
    raw_label = row.get("label")
    label_norm = str(raw_label).strip().lower() if raw_label is not None else "unknown"
    domain = str(row.get("domain") or row.get("genre") or row.get("category") or "unspecified")
    return {"text": text, "label": label_norm, "domain": domain}


def audit_dataset_files(root_dir: str) -> Dict[str, Dict[str, Any]]:
    """
    Audits row counts, label balance, domain distribution, and exact duplicate rate
    across key CSV, JSON, and JSONL datasets in `dataset_package/data/` and `data/`.
    """
    target_files = [
        "dataset_package/data/train.csv",
        "dataset_package/data/test.csv",
        "dataset_package/data/ood_test.csv",
        "data/cross_domain_benchmark.json",
        "data/kazakh_aigc_paired_2k.json",
        "data/kaz_mage_eval_6k.json",
        "data/kaz_multi_domain_train_6k.json",
        "data/kazakh_fever_train.jsonl",
        "data/kazakh_fever_dev.jsonl",
        "data/kazakh_fever_test.jsonl",
        "data/kazakh_knowledge_corpus.jsonl",
    ]
    results: Dict[str, Dict[str, Any]] = {}

    for rel_path in target_files:
        abs_path = os.path.join(root_dir, rel_path)
        if not os.path.isfile(abs_path):
            results[rel_path] = {"exists": False, "row_count": 0}
            continue

        records: List[Dict[str, Any]] = []
        if rel_path.endswith(".csv"):
            with open(abs_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    records.append(_extract_text_and_label(row))
        elif rel_path.endswith(".jsonl"):
            with open(abs_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(_extract_text_and_label(json.loads(line)))
        elif rel_path.endswith(".json"):
            with open(abs_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    for row in data:
                        records.append(_extract_text_and_label(row))

        label_counts = Counter(r["label"] for r in records)
        domain_counts = Counter(r["domain"] for r in records)
        texts = [r["text"] for r in records if r["text"]]
        unique_texts = len(set(texts))
        duplicate_rate = (
            round(1.0 - (unique_texts / len(texts)), 4) if texts else 0.0
        )

        results[rel_path] = {
            "exists": True,
            "row_count": len(records),
            "label_distribution": dict(label_counts),
            "domain_distribution": dict(domain_counts),
            "unique_text_count": unique_texts,
            "duplicate_rate": duplicate_rate,
        }

    return results


def compute_marker_leakage(texts_with_labels: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Measures overlap between a dataset's texts and `OfflineHeuristicDetector` regex markers
    (`AI_MARKERS`, `CALQUE_AND_INVARIANT_AI_PATTERNS`, `HUMAN_MARKERS`), plus 4-gram diversity.
    """
    ai_patterns = [
        re.compile(pat, re.IGNORECASE | re.UNICODE)
        for pat in (
            OfflineHeuristicDetector.AI_MARKERS
            + OfflineHeuristicDetector.CALQUE_AND_INVARIANT_AI_PATTERNS
        )
    ]
    human_patterns = [
        re.compile(pat, re.IGNORECASE | re.UNICODE)
        for pat in OfflineHeuristicDetector.HUMAN_MARKERS
    ]

    ai_total = 0
    ai_with_ai_marker = 0
    human_total = 0
    human_with_ai_marker = 0
    human_with_human_marker = 0

    all_4grams: List[tuple] = []

    for item in texts_with_labels:
        text = str(item.get("text", ""))
        raw_label = str(item.get("label", "")).strip().lower()
        is_ai = raw_label in ("1", "ai", "machine", "true")
        is_human = raw_label in ("0", "human", "false")

        has_ai_marker = any(p.search(text) for p in ai_patterns)
        has_human_marker = any(p.search(text) for p in human_patterns)

        if is_ai:
            ai_total += 1
            if has_ai_marker:
                ai_with_ai_marker += 1
        elif is_human:
            human_total += 1
            if has_ai_marker:
                human_with_ai_marker += 1
            if has_human_marker:
                human_with_human_marker += 1

        tokens = [t.lower() for t in _WORD_RE.findall(text)]
        if len(tokens) >= 4:
            for i in range(len(tokens) - 3):
                all_4grams.append(tuple(tokens[i : i + 4]))

    ai_hit_rate = round(ai_with_ai_marker / ai_total, 4) if ai_total > 0 else 0.0
    human_ai_hit_rate = (
        round(human_with_ai_marker / human_total, 4) if human_total > 0 else 0.0
    )
    human_marker_hit_rate = (
        round(human_with_human_marker / human_total, 4) if human_total > 0 else 0.0
    )
    unique_4gram_ratio = (
        round(len(set(all_4grams)) / len(all_4grams), 4) if all_4grams else 1.0
    )

    is_circular = (ai_hit_rate >= 0.80) or (unique_4gram_ratio < 0.50)

    return {
        "total_records": len(texts_with_labels),
        "ai_count": ai_total,
        "human_count": human_total,
        "ai_text_ai_marker_hit_rate": ai_hit_rate,
        "human_text_ai_marker_hit_rate": human_ai_hit_rate,
        "human_text_human_marker_hit_rate": human_marker_hit_rate,
        "unique_4gram_ratio": unique_4gram_ratio,
        "is_circular_or_template": is_circular,
    }


def audit_lexicon_promotions(root_dir: str) -> Dict[str, Any]:
    """
    Audits `data/discovered_lexicon.json` and `data/sentinel_buffer.json` to identify
    single-post promotions and standard native Kazakh roots promoted as novel stems.
    """
    lex_path = os.path.join(root_dir, "data", "discovered_lexicon.json")
    buf_path = os.path.join(root_dir, "data", "sentinel_buffer.json")

    discovered: Dict[str, Any] = {}
    if os.path.isfile(lex_path):
        with open(lex_path, "r", encoding="utf-8") as f:
            discovered = json.load(f)

    buffer_data: Dict[str, Any] = {}
    if os.path.isfile(buf_path):
        with open(buf_path, "r", encoding="utf-8") as f:
            buffer_data = json.load(f)

    roots_dict: Dict[str, Any] = (
        discovered.get("roots", discovered) if isinstance(discovered, dict) else {}
    )
    candidates_dict: Dict[str, Any] = (
        buffer_data.get("candidates", buffer_data) if isinstance(buffer_data, dict) else {}
    )

    single_post_promotions: List[str] = []
    multi_post_promotions: List[str] = []
    native_kazakh_roots_promoted: List[str] = []
    genuine_loanword_roots: List[str] = []

    for root, root_meta in sorted(roots_dict.items()):
        buf_entry = candidates_dict.get(root, {}) if isinstance(candidates_dict, dict) else {}
        if not isinstance(buf_entry, dict):
            buf_entry = {}

        distinct_posts = 1
        if isinstance(root_meta, dict) and "distinct_posts" in root_meta:
            distinct_posts = int(root_meta["distinct_posts"])
        elif "distinct_posts" in buf_entry:
            distinct_posts = int(buf_entry["distinct_posts"])
        elif "posts" in buf_entry and isinstance(buf_entry["posts"], list):
            distinct_posts = len(set(buf_entry["posts"]))

        if distinct_posts < 2:
            single_post_promotions.append(root)
        else:
            multi_post_promotions.append(root)

        if root in NATIVE_KAZAKH_DIAGNOSTIC_STEMS or root in RESERVED_NATIVE_ROOTS:
            native_kazakh_roots_promoted.append(root)
        else:
            genuine_loanword_roots.append(root)

    return {
        "total_promoted_roots": len(roots_dict),
        "promoted_roots": sorted(roots_dict.keys()),
        "single_post_promotions": single_post_promotions,
        "multi_post_promotions": multi_post_promotions,
        "native_kazakh_roots_promoted": native_kazakh_roots_promoted,
        "genuine_loanword_roots": genuine_loanword_roots,
    }
