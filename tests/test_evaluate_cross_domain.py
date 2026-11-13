# -*- coding: utf-8 -*-
"""
Unit tests for Phase 4 Cross-Domain Evaluation Runner (scripts/evaluate_cross_domain_robustness.py):
- CLI argument parsing (--benchmark-path, --output-json, --output-report, --no-onnx, --dry-run)
- Fast --dry-run execution (2 records per domain = 10 total records) with active ONNX
- Full 500-record KazAI-Bench v2 verification written cleanly to temporary directories
- Markdown/LaTeX report and JSON artifact generation with zero decorative emojis
"""

import json
import os
import re
import tempfile
import unittest

from models.domain_calibrator import ONNX_STABILITY_THRESHOLDS
from scripts.evaluate_cross_domain_robustness import (
    parse_args,
    render_cross_domain_markdown_report,
    run_cross_domain_evaluation,
)


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCHMARK_PATH = os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_cross_domain.json")
EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u26ff\u2700-\u27bf\ufe0f]")


class TestEvaluateCrossDomainRobustness(unittest.TestCase):
    def test_parse_args_defaults_and_flags(self):
        args_default = parse_args([])
        self.assertFalse(args_default.dry_run)
        self.assertTrue(args_default.use_onnx)
        self.assertTrue(args_default.benchmark_path.endswith("kazai_bench_v2_cross_domain.json"))
        self.assertTrue(args_default.output_json.endswith("cross_domain_evaluation_v2.json"))
        self.assertTrue(args_default.output_report.endswith("2026-11-13-phase4-cross-domain-v2-report.md"))

        args_custom = parse_args([
            "--benchmark-path", "custom_bench.json",
            "--output-json", "custom_out.json",
            "--output-report", "custom_rep.md",
            "--no-onnx",
            "--dry-run",
        ])
        self.assertTrue(args_custom.dry_run)
        self.assertFalse(args_custom.use_onnx)
        self.assertEqual(args_custom.benchmark_path, "custom_bench.json")
        self.assertEqual(args_custom.output_json, "custom_out.json")
        self.assertEqual(args_custom.output_report, "custom_rep.md")

    def test_dry_run_execution_creates_json_and_report(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = os.path.join(tmpdir, "dry_results.json")
            out_md = os.path.join(tmpdir, "dry_report.md")
            res = run_cross_domain_evaluation(
                benchmark_path=BENCHMARK_PATH,
                output_json=out_json,
                output_report=out_md,
                dry_run=True,
                use_onnx=True,
            )
            self.assertTrue(os.path.isfile(out_json))
            self.assertTrue(os.path.isfile(out_md))
            self.assertTrue(res["dry_run"])
            self.assertEqual(res["inference_backend"], "onnx")
            self.assertAlmostEqual(res["calibrated_threshold"], 0.25, delta=0.05)
            self.assertEqual(res["total_evaluated"], 10)
            self.assertEqual(len(res["per_domain"]), 5)
            self.assertIn("unseen_generator_breakdown", res)
            self.assertIn("empirical_attribution_benchmark", res)
            emp = res["empirical_attribution_benchmark"]
            self.assertIn("closed_set_accuracy_ai_all", emp)
            self.assertIn("logo_unseen_detection", emp)

            with open(out_md, "r", encoding="utf-8") as f:
                md_text = f.read()
            self.assertIn("Cross-Domain Multi-Genre Robustness Benchmark", md_text)
            self.assertIn("\\begin{table}", md_text)
            self.assertIsNone(EMOJI_RE.search(md_text))

    def test_full_benchmark_meets_phase4_acceptance_criteria(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = os.path.join(tmpdir, "full_results_v2.json")
            out_md = os.path.join(tmpdir, "full_report_v2.md")
            results = run_cross_domain_evaluation(
                benchmark_path=BENCHMARK_PATH,
                output_json=out_json,
                output_report=out_md,
                dry_run=False,
                use_onnx=True,
            )
            self.assertTrue(os.path.isfile(out_json))
            self.assertTrue(os.path.isfile(out_md))

        self.assertEqual(results["inference_backend"], "onnx")
        self.assertAlmostEqual(results["calibrated_threshold"], 0.25, delta=0.05)
        self.assertEqual(results["total_evaluated"], 500)
        self.assertGreaterEqual(results["aggregate"]["roc_auc"], 0.84)
        self.assertLessEqual(results["aggregate"]["roc_auc"], 0.995)

        per_dom = results["per_domain"]
        for dom_key in ("news", "academic", "official_legal", "fiction_literature", "social_casual"):
            self.assertIn(dom_key, per_dom)
            m = per_dom[dom_key]
            self.assertGreaterEqual(
                m["roc_auc"],
                0.75,
                msg=f"Domain {dom_key} ROC-AUC {m['roc_auc']} must be >= 0.75 on KazAI-Bench v2",
            )
            self.assertIn("transfer_gap_auc", m)
            self.assertIn("attribution_accuracy", m)
            self.assertIn("unseen_ood_recall", m)
            self.assertIn("threshold_stability_curve", m)
            self.assertEqual(len(m["threshold_stability_curve"]), len(ONNX_STABILITY_THRESHOLDS))

        breakdown = results["unseen_generator_breakdown"]
        self.assertIn("human", breakdown)
        self.assertIn("Adaption-LLM-Kazakh", breakdown)
        self.assertIn("Alpaca-Kazakh-LLM", breakdown)
        self.assertIn("Qwen-2.5-7B-Instruct", breakdown)

        # Calibrated Phase 2 OOD boundary must robustly reject non-calque unseen Kazakh LLMs
        self.assertIsNotNone(results["aggregate"]["unseen_ood_recall"])
        self.assertGreater(results["aggregate"]["unseen_ood_recall"], 0.50)

        self.assertIn("empirical_attribution_benchmark", results)
        emp = results["empirical_attribution_benchmark"]
        self.assertEqual(emp["total_ai_evaluated"], 250)
        self.assertGreaterEqual(emp["closed_set_accuracy_ai_all"], 0.60)
        self.assertGreaterEqual(emp["closed_set_accuracy_stage1_flagged"], 0.65)
        self.assertGreater(emp["logo_mean_raw_ood_recall"], 0.20)

        md_report = render_cross_domain_markdown_report(results)
        self.assertIsNone(EMOJI_RE.search(md_report))


if __name__ == "__main__":
    unittest.main()
