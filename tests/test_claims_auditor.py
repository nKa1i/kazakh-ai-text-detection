# -*- coding: utf-8 -*-
"""Tests for Sub-Project 1 Empirical Claims & Reproducibility Auditor."""

import json
import os
import sys
import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.audit.artifact_verifier import (
    audit_dataset_files,
    audit_lexicon_promotions,
    compute_marker_leakage,
    inspect_model_artifacts,
)


def test_inspect_model_artifacts_detects_missing_onnx_and_parses_pt_zip():
    result = inspect_model_artifacts(REPO_ROOT)
    assert "onnx_weights" in result
    assert result["onnx_weights"]["models/weights/model_quantized.onnx"]["exists"] is False
    assert result["onnx_weights"]["models/weights/model.onnx"]["exists"] is False
    assert result["onnx_fallback_active_by_default"] is True

    pt_info = result["pytorch_checkpoints"]["output/best_ours_morpho_verifier.pt"]
    assert pt_info["exists"] is True
    assert pt_info["size_bytes"] > 100_000_000
    assert pt_info["has_encoder_weights"] is True
    assert pt_info["has_classifier_weights"] is True
    assert pt_info["has_dual_stream_gate"] is False
    assert pt_info["inferred_architecture"] == "MorphoVerifier_SingleStream_NLI"


def test_audit_dataset_files_counts_rows_accurately():
    datasets = audit_dataset_files(REPO_ROOT)
    assert datasets["dataset_package/data/train.csv"]["row_count"] == 8848
    assert datasets["dataset_package/data/test.csv"]["row_count"] == 67
    assert datasets["dataset_package/data/ood_test.csv"]["row_count"] == 1317
    assert datasets["data/cross_domain_benchmark.json"]["row_count"] == 500
    assert datasets["data/kazakh_aigc_paired_2k.json"]["row_count"] == 2000
    assert datasets["data/kazakh_fever_train.jsonl"]["row_count"] == 638
    assert datasets["data/kazakh_fever_dev.jsonl"]["row_count"] == 135
    assert datasets["data/kazakh_fever_test.jsonl"]["row_count"] == 141
    assert datasets["data/kazakh_knowledge_corpus.jsonl"]["row_count"] == 152


def test_compute_marker_leakage_flags_circular_cross_domain_benchmark():
    bench_path = os.path.join(REPO_ROOT, "data", "cross_domain_benchmark.json")
    with open(bench_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    leakage = compute_marker_leakage(records)
    assert leakage["total_records"] == 500
    assert leakage["ai_count"] == 250
    assert leakage["human_count"] == 250
    assert leakage["ai_text_ai_marker_hit_rate"] >= 0.90
    assert leakage["is_circular_or_template"] is True


def test_audit_lexicon_promotions_identifies_single_post_and_native_roots():
    lex_audit = audit_lexicon_promotions(REPO_ROOT)
    assert lex_audit["total_promoted_roots"] == 10
    assert "билет" in lex_audit["single_post_promotions"]
    assert "официант" in lex_audit["single_post_promotions"]
    assert len(lex_audit["single_post_promotions"]) == 7
    assert "сөйле" in lex_audit["native_kazakh_roots_promoted"]
    assert "қонақ" in lex_audit["native_kazakh_roots_promoted"]
    assert len(lex_audit["genuine_loanword_roots"]) == 2
