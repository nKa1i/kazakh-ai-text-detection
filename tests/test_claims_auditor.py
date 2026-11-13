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
from src.audit.latex_claim_extractor import (
    audit_scalar_claims,
    classify_thesis_tables,
    extract_latex_tables,
)
from scripts.audit_thesis_claims import (
    render_markdown_audit_report,
    run_full_claims_audit,
)


def test_inspect_model_artifacts_detects_missing_onnx_and_parses_pt_zip(tmp_path):
    # Missing ONNX fallback detection is tested deterministically on tmp_path
    tmp_result = inspect_model_artifacts(str(tmp_path))
    assert tmp_result["onnx_fallback_active_by_default"] is True
    assert tmp_result["onnx_weights"]["models/weights/model_quantized.onnx"]["exists"] is False
    assert tmp_result["onnx_weights"]["models/weights/model.onnx"]["exists"] is False

    # On REPO_ROOT, verify output/best_ours_morpho_verifier.pt and check fallback logic consistency
    result = inspect_model_artifacts(REPO_ROOT)
    assert "onnx_weights" in result
    assert result["onnx_fallback_active_by_default"] == (
        not any(v["exists"] for v in result["onnx_weights"].values())
    )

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





def test_extract_latex_tables_finds_all_tables_in_chapters_3_to_5():
    ch3 = os.path.join(REPO_ROOT, "thesis", "chapters", "03_linguistic_foundation.tex")
    ch4 = os.path.join(REPO_ROOT, "thesis", "chapters", "04_morpho_contrastive_detection.tex")
    ch5 = os.path.join(REPO_ROOT, "thesis", "chapters", "05_factual_verification_and_fever.tex")

    t3 = extract_latex_tables(ch3)
    t4 = extract_latex_tables(ch4)
    t5 = extract_latex_tables(ch5)

    assert [t["label"] for t in t3] == ["tab:continuous_learning_before_after"]
    assert [t["label"] for t in t4] == [
        "tab:in_domain_results",
        "tab:ood_transfer_matrix",
        "tab:phase4_cross_domain_robustness",
        "tab:logo_evaluation",
    ]
    assert [t["label"] for t in t5] == [
        "tab:dataset_stats",
        "tab:retrieval_results",
        "tab:verification_results",
        "tab:ablation_results",
    ]


def test_classify_thesis_tables_assigns_accurate_verdicts():
    verdicts = {item["label"]: item for item in classify_thesis_tables(REPO_ROOT)}
    assert len(verdicts) == 9

    assert verdicts["tab:phase4_cross_domain_robustness"]["verdict"] == "SYNTHETIC_OR_CIRCULAR"
    assert verdicts["tab:continuous_learning_before_after"]["verdict"] == "SYNTHETIC_OR_CIRCULAR"
    assert verdicts["tab:in_domain_results"]["verdict"] == "DISCREPANT_ARTIFACT"
    assert verdicts["tab:retrieval_results"]["verdict"] == "DISCREPANT_ARTIFACT"
    assert verdicts["tab:verification_results"]["verdict"] == "DISCREPANT_ARTIFACT"
    assert verdicts["tab:ablation_results"]["verdict"] == "DISCREPANT_ARTIFACT"
    assert verdicts["tab:dataset_stats"]["verdict"] == "PARTIALLY_VERIFIED"
    assert verdicts["tab:ood_transfer_matrix"]["verdict"] == "REPRODUCIBLE_WITH_KAGGLE_RUN"
    assert verdicts["tab:logo_evaluation"]["verdict"] == "REPRODUCIBLE_WITH_KAGGLE_RUN"


def test_audit_scalar_claims_flags_token_inflation_and_mcnemar_mismatches():
    claims = {c["claim_id"]: c for c in audit_scalar_claims(REPO_ROOT)}
    assert claims["ch3_token_inflation_mbert"]["status"] == "DISCREPANT"
    assert claims["ch4_mcnemar_short_fp"]["status"] == "DISCREPANT"
    assert claims["ch5_knowledge_corpus_250k"]["status"] == "DISCREPANT"


def test_run_full_claims_audit_and_render_markdown(tmp_path):
    json_out = tmp_path / "claims_audit_report.json"
    md_out = tmp_path / "2026-11-12-claims-audit.md"

    report = run_full_claims_audit(
        REPO_ROOT,
        output_json_path=str(json_out),
        output_md_path=str(md_out),
    )

    assert json_out.is_file()
    assert md_out.is_file()
    assert report["summary"]["total_tables_audited"] == 9
    assert report["summary"]["verdict_counts"]["SYNTHETIC_OR_CIRCULAR"] == 2
    assert report["summary"]["verdict_counts"]["DISCREPANT_ARTIFACT"] == 4
    assert report["summary"]["verdict_counts"]["REPRODUCIBLE_WITH_KAGGLE_RUN"] == 2
    assert report["summary"]["verdict_counts"]["PARTIALLY_VERIFIED"] == 1

    md_text = md_out.read_text(encoding="utf-8")
    assert "# Dissertation Empirical Claims & Reproducibility Audit Report" in md_text
    assert "tab:phase4_cross_domain_robustness" in md_text
    assert "SYNTHETIC_OR_CIRCULAR" in md_text
    assert "Sub-Project 2" in md_text


