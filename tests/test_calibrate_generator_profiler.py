# -*- coding: utf-8 -*-
"""Tests for zero-leakage offline generator profiler calibration and drift checks."""

import os
import sys
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.calibrate_generator_profiler import (
    run_train_calibration,
    validate_calibration_input_path,
)


class TestCalibrateGeneratorProfiler(unittest.TestCase):
    def test_leakage_guard_blocks_test_and_cross_domain_paths(self):
        for forbidden in (
            "data/kazai_bench_v2_test.csv",
            "data/kazai_bench_v2_cross_domain.json",
            os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_test.csv"),
            os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_cross_domain.json"),
        ):
            with self.assertRaises(ValueError):
                validate_calibration_input_path(forbidden)

        ok = validate_calibration_input_path(
            os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_train.csv")
        )
        self.assertTrue(ok.endswith("kazai_bench_v2_train.csv"))

    def test_calibration_check_passes_with_zero_drift(self):
        report = run_train_calibration(
            train_csv_path=os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_train.csv"),
            output_json=None,
            apply_to_profiler=False,
            check_only=True,
        )
        self.assertEqual(report["train_ai_rows"], 800)
        self.assertGreaterEqual(report["cv5_closed_set_accuracy"], 0.78)
        self.assertGreaterEqual(report["cv5_within_news_accuracy"], 0.70)
        self.assertTrue(report["drift_check_passed"])
