import json
import os
import re

import numpy as np
import pytest

from models.continuous_evaluator import ContinuousLearningEvaluator
from models.document_detector import ONNXDualStreamDetector
from models.domain_calibrator import ONNX_STABILITY_THRESHOLDS
from models.generator_profiler import MultiModelGeneratorProfiler
from scripts.evaluate_cross_domain_robustness import run_cross_domain_evaluation
from scripts.evaluate_statistical_significance import (
    _compute_mcnemar_pair,
    compute_mcnemar_test,
    evaluate_statistical_significance_v2,
)
from src.auto_fst.overlay import DynamicFSTOverlay


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u26ff\u2700-\u27bf\ufe0f]")


def test_phase4_cross_domain_runs_active_onnx_on_kazai_bench_v2(tmp_path):
    out_json = tmp_path / "cross_domain_evaluation_v2.json"
    out_md = tmp_path / "phase4_cross_domain_v2_report.md"

    res = run_cross_domain_evaluation(
        benchmark_path=os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_cross_domain.json"),
        output_json=str(out_json),
        output_report=str(out_md),
        dry_run=True,
        use_onnx=True,
    )

    assert res["inference_backend"] == "onnx"
    assert abs(float(res["calibrated_threshold"]) - 0.25) < 0.05
    assert res["total_evaluated"] == 10
    assert len(res["per_domain"]) == 5
    assert "unseen_generator_breakdown" in res
    assert len(res["unseen_generator_breakdown"]) >= 1
    assert "empirical_attribution_benchmark" in res
    assert "logo_unseen_detection" in res["empirical_attribution_benchmark"]
    assert len(res["threshold_stability_curve"]) == len(ONNX_STABILITY_THRESHOLDS)
    assert out_json.is_file()
    assert out_md.is_file()
    assert EMOJI_RE.search(out_md.read_text(encoding="utf-8")) is None


def test_continuous_evaluator_uses_active_onnx_and_hot_reloads_fst(tmp_path):
    staged_dir = tmp_path / "social_staged_v2"
    staged_dir.mkdir(parents=True, exist_ok=True)
    batch_payload = {
        "batch_id": "batch_001",
        "verified": True,
        "items": [
            {
                "comment_id": "c1",
                "post_id": "p1",
                "verified": True,
                "discarded": False,
                "text_anonymized": "Достармен вайбтадық, кринжден шаршадық.",
            },
            {
                "comment_id": "c2",
                "post_id": "p2",
                "verified": True,
                "discarded": False,
                "text_anonymized": "Бұл тренд нағыз кринж болды, вайбы жоқ.",
            },
        ],
    }
    (staged_dir / "batch_001.json").write_text(
        json.dumps(batch_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lexicon_path = tmp_path / "discovered_lexicon_v2.json"
    seed_overlay = DynamicFSTOverlay(lexicon_path=str(lexicon_path), auto_load_discovered=False)
    seed_overlay.register_root("вайб", {"harmony": "hard", "coda": "voiced", "origin": "threads_sentinel"})
    seed_overlay.register_root("кринж", {"harmony": "hard", "coda": "voiced", "origin": "threads_sentinel"})
    seed_overlay.save_to_json(str(lexicon_path))

    buffer_path = tmp_path / "sentinel_buffer_v2.json"
    eval_output = tmp_path / "continuous_learning_eval_v2.json"
    report_output = tmp_path / "continuous_learning_report_v2.md"

    evaluator = ContinuousLearningEvaluator(
        staged_dir=str(staged_dir),
        benchmark_path=os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_cross_domain.json"),
        lexicon_path=str(lexicon_path),
        buffer_path=str(buffer_path),
        eval_output_path=str(eval_output),
        report_output_path=str(report_output),
        calibrated_threshold=None,
        use_onnx=True,
    )

    assert abs(float(evaluator.calibrated_threshold) - 0.25) < 0.05

    overlay = DynamicFSTOverlay(lexicon_path=str(lexicon_path), auto_load_discovered=True)
    det = evaluator._make_detector(overlay)

    assert isinstance(det, ONNXDualStreamDetector)
    assert det.is_onnx_active is True
    assert det.morpheme_tokenizer.fst is overlay
    assert det.fallback_detector.fst is overlay
    assert det.profiler.fst is overlay

    sample_res = det.predict_document("Достармен вайбтадық, кринжден шаршадық.")
    assert sample_res is not None
    assert det._last_inference_backend == "onnx"

    result = evaluator.run_evaluation(dry_run_benchmark=True, persist_outputs=True)
    assert result["inference_backend"] == "onnx"
    assert abs(float(result["calibrated_threshold"]) - 0.25) < 0.05
    assert result["social_adaptation"]["inference_backend"] == "onnx"
    assert result["shadow_benchmark"]["inference_backend"] == "onnx"
    assert eval_output.is_file()
    assert report_output.is_file()
    assert EMOJI_RE.search(report_output.read_text(encoding="utf-8")) is None


def test_statistical_significance_v2_computes_real_mcnemar_and_bootstrap(tmp_path):
    out_json = tmp_path / "statistical_significance_v2.json"
    out_md = tmp_path / "statistical_significance_v2_report.md"

    res = evaluate_statistical_significance_v2(
        test_csv_path=os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_test.csv"),
        weights_path=os.path.join(PROJECT_ROOT, "models", "weights", "dual_stream_best.pt"),
        vocab_path=os.path.join(PROJECT_ROOT, "models", "weights", "vocab.json"),
        config_path=os.path.join(PROJECT_ROOT, "models", "weights", "model_config.json"),
        onnx_path=os.path.join(PROJECT_ROOT, "models", "weights", "model_quantized.onnx"),
        output_json_path=str(out_json),
        output_report_path=str(out_md),
        n_bootstraps=100,
        seed=42,
    )

    assert res["n_test"] == 400
    assert "mcnemar_overall" in res
    assert "contingency_matrix" in res["mcnemar_overall"]
    assert sum(sum(r) for r in res["mcnemar_overall"]["contingency_matrix"]) == 400
    assert "mcnemar_onnx_vs_semantic" in res
    assert "delta_dual_vs_semantic" in res["bootstrap_ci"]
    assert "onnx_int8_metrics" in res
    assert 0.80 <= float(res["onnx_int8_metrics"]["roc_auc"]) <= 0.995
    assert "dual_stream_pt_metrics" in res
    assert "semantic_only_metrics" in res
    assert "short_text_subset" in res
    assert "mcnemar_onnx_vs_pt" in res["short_text_subset"]
    assert "median_word_subset" in res
    assert out_json.is_file()
    assert out_md.is_file()
    report_text = out_md.read_text(encoding="utf-8")
    assert "McNemar ONNX INT8 vs Semantic-Only" in report_text
    assert "Bootstrap Delta" in report_text
    assert EMOJI_RE.search(report_text) is None


def test_mcnemar_edwards_clamps_tied_discordant_pairs_to_zero():
    y_true = np.array([0, 1, 0, 1])
    preds_a = np.array([0, 0, 0, 1])  # misses idx 1 -> n_01 = 1 (with B correct at idx 1), hits idx 2 -> n_10 = 1
    preds_b = np.array([0, 1, 1, 1])

    legacy_res = compute_mcnemar_test(y_true, preds_a, preds_b)
    assert legacy_res["contingency_matrix"] == [[2, 1], [1, 0]]
    assert legacy_res["chi2_statistic"] == 0.0
    assert legacy_res["p_value"] == 1.0

    v2_res = _compute_mcnemar_pair(y_true, preds_a, preds_b, "model_a", "model_b")
    assert v2_res["contingency_matrix"] == [[2, 1], [1, 0]]
    assert v2_res["chi2"] == 0.0
    assert v2_res["p_value"] == 1.0
    assert v2_res["exact_binomial_p"] == 1.0


def test_profiler_respects_calibrated_human_threshold_for_intermediate_ai_scores():
    profiler = MultiModelGeneratorProfiler()
    text = "Сонымен қатар, қорытындылай келе маңызды рөл атқарады және болып табылады."

    # Default legacy caller preserves 0.40 cutoff when human_threshold is omitted
    legacy_prof = profiler.profile_document(text, ai_probability=0.30, verdict="Machine-Generated")
    assert legacy_prof.predicted_family == "Authentic Human"

    # Explicit calibrated threshold 0.25 treats 0.30 as AI, not Authentic Human
    calibrated_prof = profiler.profile_document(
        text,
        ai_probability=0.30,
        verdict="Machine-Generated",
        human_threshold=0.25,
    )
    assert calibrated_prof.predicted_family != "Authentic Human"

    # End-to-end check through ONNXDualStreamDetector.predict_document at threshold 0.25
    det = ONNXDualStreamDetector(calibrated_threshold=0.25)
    assert det.is_onnx_active is True
    det._score_batch = lambda batch_texts: [(0.30, 0.50) for _ in batch_texts]
    doc_res = det.predict_document(text)
    assert doc_res.verdict == "Machine-Generated"
    assert doc_res.generator_profile is not None
    assert doc_res.generator_profile["predicted_family"] != "Authentic Human"


def test_continuous_evaluator_hot_reload_shifts_onnx_and_rejects_bad_explicit_config(tmp_path):
    with pytest.raises(FileNotFoundError):
        ContinuousLearningEvaluator(
            use_onnx=True,
            model_config_path=str(tmp_path / "missing_config.json"),
        )

    bad_cfg = tmp_path / "bad_config.json"
    bad_cfg.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError):
        ContinuousLearningEvaluator(
            use_onnx=True,
            model_config_path=str(bad_cfg),
        )

    evaluator = ContinuousLearningEvaluator(
        benchmark_path=os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_cross_domain.json"),
        lexicon_path=str(tmp_path / "lex.json"),
        buffer_path=str(tmp_path / "buf.json"),
        eval_output_path=str(tmp_path / "eval.json"),
        report_output_path=str(tmp_path / "rep.md"),
        use_onnx=True,
    )

    sample = "Достармен вайбтадық, кринжден шаршадық."
    overlay_before = DynamicFSTOverlay(auto_load_discovered=False)
    overlay_after = DynamicFSTOverlay(auto_load_discovered=False)
    overlay_after.register_root("вайб", {"harmony": "hard", "coda": "voiced", "origin": "threads_sentinel"})
    overlay_after.register_root("кринж", {"harmony": "hard", "coda": "voiced", "origin": "threads_sentinel"})

    det_before = evaluator._make_detector(overlay_before)
    det_after = evaluator._make_detector(overlay_after)
    res_before = det_before.predict_document(sample)
    res_after = det_after.predict_document(sample)

    assert det_before._last_inference_backend == "onnx"
    assert det_after._last_inference_backend == "onnx"
    assert (
        res_before.document_ai_probability != res_after.document_ai_probability
        or res_before.chunks[0].gate_value != res_after.chunks[0].gate_value
    )

    # Active ONNX quarantine path also works cleanly when a candidate stem passes shadow benchmark
    with open(os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_cross_domain.json"), "r", encoding="utf-8") as f:
        bench = json.load(f)
    mini_bench = [r for r in bench if r.get("domain") == "news"][:4]
    accepted, quarantined = evaluator.quarantine_regressing_stems(
        {"вайб": {"harmony": "hard", "coda": "voiced"}},
        mini_bench,
    )
    assert "вайб" in accepted
    assert quarantined == []
