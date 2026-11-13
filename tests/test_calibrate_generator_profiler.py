# -*- coding: utf-8 -*-
"""Tests for zero-leakage offline generator profiler calibration and drift checks."""

import importlib
import os
import sys
import unittest
from unittest.mock import patch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import models.generator_profiler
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

    def test_simultaneous_write_and_check_reloads_live_module(self):
        with patch("scripts.calibrate_generator_profiler._update_profiler_files") as mock_update:
            models.generator_profiler.EMPIRICAL_CLASS_STATS = {}
            try:
                report = run_train_calibration(
                    train_csv_path=os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_train.csv"),
                    output_json=None,
                    apply_to_profiler=True,
                    check_only=True,
                )
                mock_update.assert_called_once()
                self.assertTrue(report["drift_check_passed"])
                self.assertTrue(bool(models.generator_profiler.EMPIRICAL_CLASS_STATS))
            finally:
                importlib.reload(models.generator_profiler)
