# -*- coding: utf-8 -*-
"""
tests/test_continuous_learning_loop.py: Comprehensive unit and integration test suite
for Track 1 Automated Continuous Learning Loop (Persistent Sentinel Buffer,
DynamicFSTOverlay Auto-Loading/Hot-Reload, Dynamic Gate Adaptation, Shadow Benchmark
Quarantine, and Before-vs-After Continuous Learning Evaluation).
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import unittest

from src.auto_fst.overlay import DynamicFSTOverlay
from src.auto_fst.guard import RegressionGuard
from models.fst_sentinel import (
    AutoFSTSentinel,
    passes_morphophonological_promotion,
)
from models.heuristic_detector import OfflineHeuristicDetector
from models.document_detector import ONNXDualStreamDetector
from models.continuous_evaluator import ContinuousLearningEvaluator
from scripts.run_continuous_learning import run_continuous_learning_pipeline
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u26ff\u2700-\u27bf\ufe0f]")


class TestTask1OverlayAutoLoadAndHotReload(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.lexicon_path = os.path.join(self.tmpdir.name, "discovered_lexicon.json")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_overlay_auto_loads_discovered_lexicon_on_init(self):
        payload = {
            "version": "1.0.0",
            "roots": {
                "мазақ": {
                    "harmony": "hard",
                    "coda": "voiceless",
                    "origin": "threads_sentinel",
                }
            },
        }
        with open(self.lexicon_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        overlay = DynamicFSTOverlay(lexicon_path=self.lexicon_path, auto_load_discovered=True)
        self.assertIn("мазақ", overlay.custom_lexicon)
        self.assertIn("мазақ", overlay.loanword_roots)
        segmented = overlay.analyze_and_segment("Олар бізді мазақтап күлді")
        self.assertIn("мазақ -та -п", segmented)

    def test_overlay_hot_reload_and_corrupted_json_resilience(self):
        overlay = DynamicFSTOverlay(lexicon_path=self.lexicon_path, auto_load_discovered=False)
        self.assertNotIn("официант", overlay.custom_lexicon)

        # Write corrupted JSON first -> should return 0 and not crash
        with open(self.lexicon_path, "w", encoding="utf-8") as f:
            f.write("{corrupted_json: [1, 2")
        loaded_corrupt = overlay.reload_discovered_lexicon()
        self.assertEqual(loaded_corrupt, 0)

        # Write valid lexicon and hot-reload
        writer_overlay = DynamicFSTOverlay(lexicon_path=self.lexicon_path, auto_load_discovered=False)
        writer_overlay.register_root("официант", {"harmony": "hard", "coda": "voiceless"})
        writer_overlay.save_to_json(self.lexicon_path)

        loaded_valid = overlay.reload_discovered_lexicon()
        self.assertEqual(loaded_valid, 1)
        self.assertIn("официант", overlay.custom_lexicon)
        self.assertIn("официант", overlay.loanword_roots)

    def test_guard_blocks_kazakhstan_false_peeling_stem(self):
        guard = RegressionGuard()
        ok, reason = guard.validate_candidate("қазақс")
        self.assertFalse(ok)
        self.assertIn("Reserved native root", reason)


class TestTask2SentinelBufferAndPromotion(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.lexicon_path = os.path.join(self.tmpdir.name, "discovered_lexicon.json")
        self.buffer_path = os.path.join(self.tmpdir.name, "sentinel_buffer.json")
        self.audit_path = os.path.join(self.tmpdir.name, "sentinel_audit.json")
        self.staged_dir = os.path.join(self.tmpdir.name, "threads_staged")
        os.makedirs(self.staged_dir, exist_ok=True)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_persistent_buffer_roundtrip_and_set_serialization(self):
        sentinel1 = AutoFSTSentinel(
            lexicon_path=self.lexicon_path,
            buffer_path=self.buffer_path,
            audit_path=self.audit_path,
            min_distinct_posts=3,
            min_distinct_affixes=2,
        )
        batch1 = {
            "schema_version": "1.0",
            "batch_id": "b1",
            "verified": True,
            "items": [
                {
                    "comment_id": "c1",
                    "post_id": "post_1",
                    "text_anonymized": "Кеше трендтен жаңа видео көрдім.",
                    "verified": True,
                    "discarded": False,
                }
            ],
        }
        sentinel1.process_batch(batch1)
        self.assertTrue(os.path.isfile(self.buffer_path))

        with open(self.buffer_path, "r", encoding="utf-8") as f:
            raw_buf = json.load(f)
        self.assertIn("candidates", raw_buf)
        self.assertIn("тренд", raw_buf["candidates"])
        # Verify JSON lists are sorted strings, not Python set reprs
        self.assertIsInstance(raw_buf["candidates"]["тренд"]["posts"], list)
        self.assertIsInstance(raw_buf["candidates"]["тренд"]["affixes"], list)

        # Second sentinel instance loads persisted buffer and continues accumulation
        sentinel2 = AutoFSTSentinel(
            lexicon_path=self.lexicon_path,
            buffer_path=self.buffer_path,
            audit_path=self.audit_path,
            min_distinct_posts=3,
            min_distinct_affixes=2,
        )
        self.assertIn("тренд", sentinel2.buffer)
        self.assertIsInstance(sentinel2.buffer["тренд"]["posts"], set)
        self.assertIsInstance(sentinel2.buffer["тренд"]["affixes"], set)
        self.assertIn("post_1", sentinel2.buffer["тренд"]["posts"])

    def test_corrupted_or_empty_buffer_file_handled_gracefully(self):
        with open(self.buffer_path, "w", encoding="utf-8") as f:
            f.write("{invalid json")

        sentinel = AutoFSTSentinel(
            lexicon_path=self.lexicon_path,
            buffer_path=self.buffer_path,
            audit_path=self.audit_path,
        )
        self.assertEqual(sentinel.buffer, {})

        # Empty file check
        with open(self.buffer_path, "w", encoding="utf-8") as f:
            f.write("")
        self.assertEqual(sentinel.load_buffer(), 0)
        self.assertEqual(sentinel.buffer, {})

    def test_morphophonological_promotion_and_batch_replay(self):
        ok_single, rule_single = passes_morphophonological_promotion(
            "официант",
            {
                "posts": {"p1"},
                "affixes": {"тан"},
                "count": 1,
                "harmony": "hard",
                "coda": "voiceless",
            },
            min_distinct_posts=3,
            min_distinct_affixes=2,
        )
        self.assertFalse(ok_single)
        self.assertEqual(rule_single, "")

        ok_voiceless, rule_name = passes_morphophonological_promotion(
            "официант",
            {
                "posts": {"p1", "p2"},
                "affixes": {"тан"},
                "count": 2,
                "harmony": "hard",
                "coda": "voiceless",
            },
            min_distinct_posts=3,
            min_distinct_affixes=2,
        )
        self.assertTrue(ok_voiceless)
        self.assertEqual(rule_name, "voiceless_coda_assimilation")

        # Write two verified batch files into staged_dir (one marked sentinel_processed=True)
        b1_path = os.path.join(self.staged_dir, "batch_01.json")
        b2_path = os.path.join(self.staged_dir, "batch_02.json")
        with open(b1_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "batch_id": "batch_01",
                    "verified": True,
                    "sentinel_processed": True,
                    "items": [
                        {
                            "comment_id": "c1",
                            "post_id": "p1",
                            "text_anonymized": "Официанттан бос орын сұрап, достармен вайбтадық.",
                            "verified": True,
                            "discarded": False,
                        },
                        {
                            "comment_id": "c2",
                            "post_id": "p2",
                            "text_anonymized": "Официанттан мәзір алып, кринжден шаршадық.",
                            "verified": True,
                            "discarded": False,
                        },
                    ],
                },
                f,
                ensure_ascii=False,
            )
        with open(b2_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "batch_id": "batch_02",
                    "verified": True,
                    "sentinel_processed": False,
                    "items": [
                        {
                            "comment_id": "c3",
                            "post_id": "p3",
                            "text_anonymized": "Кеше қазақша сөйлеген қонақтар кринжді түсінбей, броньды тексерді.",
                            "verified": True,
                            "discarded": False,
                        },
                        {
                            "comment_id": "c4",
                            "post_id": "p4",
                            "text_anonymized": "Бүгін вайбтан кейін достармен кринжге күліп, броньға хабарласып, қазақша сөйлейді.",
                            "verified": True,
                            "discarded": False,
                        },
                    ],
                },
                f,
                ensure_ascii=False,
            )

        sentinel = AutoFSTSentinel(
            lexicon_path=self.lexicon_path,
            buffer_path=self.buffer_path,
            audit_path=self.audit_path,
        )
        stats = sentinel.replay_staged_batches(staged_dir=self.staged_dir, force_replay=True)
        self.assertEqual(stats.batches_processed, 2)
        self.assertEqual(stats.comments_scored, 4)
        self.assertIn("официант", stats.promoted_stems)
        self.assertIn("кринж", stats.promoted_stems)
        self.assertIn("вайб", stats.promoted_stems)
        self.assertIn("бронь", stats.promoted_stems)
        self.assertNotIn("сөйле", stats.promoted_stems)
        self.assertIn("официант", sentinel.overlay.custom_lexicon)
        self.assertIn("кринж", sentinel.overlay.custom_lexicon)
        self.assertIn("вайб", sentinel.overlay.custom_lexicon)
        self.assertIn("бронь", sentinel.overlay.custom_lexicon)
        self.assertNotIn("сөйле", sentinel.overlay.custom_lexicon)

    def test_zero_emojis_in_fst_sentinel(self):
        sentinel_path = os.path.join(PROJECT_ROOT, "models", "fst_sentinel.py")
        with open(sentinel_path, "r", encoding="utf-8") as f:
            content = f.read()
        emojis_found = EMOJI_RE.findall(content)
        self.assertEqual(emojis_found, [], f"Decorative emojis detected: {emojis_found}")



class TestTask3DetectorDynamicGateAdaptation(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.lexicon_path = os.path.join(self.tmpdir.name, "discovered_lexicon.json")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_heuristic_detector_adapts_dynamic_gate_without_restart(self):
        overlay = DynamicFSTOverlay(lexicon_path=self.lexicon_path, auto_load_discovered=False)
        detector = OfflineHeuristicDetector(fst_overlay=overlay)

        comment = "Официанттан бос орын сұрап, бізді мазақтап күлді."
        gate_before = detector.compute_dynamic_gate(comment)

        # Register roots on overlay directly -> detector must dynamically sync loanword_set
        overlay.register_root("официант", {"harmony": "hard", "coda": "voiceless"})
        overlay.register_root("мазақ", {"harmony": "hard", "coda": "voiceless"})
        gate_after = detector.compute_dynamic_gate(comment)

        self.assertLess(
            gate_after,
            gate_before,
            "Dynamic gate g must decrease (increasing morphological weight 1 - g) when novel roots are recognized",
        )
        self.assertIn("официант", detector.loanword_set)
        self.assertIn("мазақ", detector.loanword_set)

    def test_onnx_dual_stream_detector_reload_lexicon(self):
        writer = DynamicFSTOverlay(lexicon_path=self.lexicon_path, auto_load_discovered=False)
        writer.register_root("официант", {"harmony": "hard", "coda": "voiceless"})
        writer.register_root("мазақ", {"harmony": "hard", "coda": "voiceless"})
        writer.save_to_json(self.lexicon_path)

        onnx_det = ONNXDualStreamDetector(model_path="non_existent.onnx")
        loaded_count = onnx_det.reload_lexicon(self.lexicon_path)
        self.assertEqual(loaded_count, 2)
        self.assertIn("официант", onnx_det.fallback_detector.loanword_set)
        self.assertIn("мазақ", onnx_det.fallback_detector.loanword_set)



class TestTask4ContinuousEvaluatorAndQuarantine(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.staged_dir = os.path.join(self.tmpdir.name, "threads_staged")
        os.makedirs(self.staged_dir, exist_ok=True)
        self.lexicon_path = os.path.join(self.tmpdir.name, "discovered_lexicon.json")
        self.buffer_path = os.path.join(self.tmpdir.name, "sentinel_buffer.json")
        self.eval_json_path = os.path.join(self.tmpdir.name, "continuous_learning_eval.json")
        self.report_md_path = os.path.join(self.tmpdir.name, "report.md")

        # Create staged verified batch
        batch_file = os.path.join(self.staged_dir, "batch_test.json")
        with open(batch_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "batch_id": "batch_test",
                    "verified": True,
                    "items": [
                        {
                            "comment_id": "c1",
                            "post_id": "p1",
                            "text_anonymized": "Официанттан бос орын сұрап, бізді мазақтап күлді.",
                            "verified": True,
                            "discarded": False,
                        },
                        {
                            "comment_id": "c2",
                            "post_id": "p2",
                            "text_anonymized": "Біз қазақша сөйлеген кезде билеттері арзан болды.",
                            "verified": True,
                            "discarded": False,
                        },
                    ],
                },
                f,
                ensure_ascii=False,
            )

        # Create promoted lexicon
        overlay = DynamicFSTOverlay(lexicon_path=self.lexicon_path, auto_load_discovered=False)
        overlay.register_root("официант", {"harmony": "hard", "coda": "voiceless", "origin": "threads_sentinel"})
        overlay.register_root("мазақ", {"harmony": "hard", "coda": "voiceless", "origin": "threads_sentinel"})
        overlay.register_root("билет", {"harmony": "soft", "coda": "voiceless", "origin": "threads_sentinel"})
        overlay.register_root("сөйле", {"harmony": "soft", "coda": "voiced", "origin": "threads_sentinel"})
        overlay.save_to_json(self.lexicon_path)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_before_vs_after_social_and_shadow_evaluation(self):
        evaluator = ContinuousLearningEvaluator(
            staged_dir=self.staged_dir,
            benchmark_path=os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_cross_domain.json"),
            lexicon_path=self.lexicon_path,
            buffer_path=self.buffer_path,
            eval_output_path=self.eval_json_path,
            report_output_path=self.report_md_path,
            use_onnx=True,
        )
        result = evaluator.run_evaluation(dry_run_benchmark=True)

        self.assertEqual(result["inference_backend"], "onnx")
        self.assertAlmostEqual(result["calibrated_threshold"], 0.30, delta=0.15)

        social = result["social_adaptation"]
        self.assertEqual(social["inference_backend"], "onnx")
        self.assertEqual(social["comments_evaluated"], 2)
        self.assertLess(social["oov_stems_after"], social["oov_stems_before"])
        self.assertGreater(social["oov_reduction_count"], 0)
        self.assertGreater(social["newly_recognized_occurrences"], 0)
        self.assertTrue(0.0 <= social["fpr_before"] <= 1.0)
        self.assertTrue(0.0 <= social["fpr_after"] <= 1.0)
        self.assertTrue(math.isfinite(social["delta_gate"]))
        self.assertTrue(0.0 <= social["mean_gate_after"] <= 1.0)

        bench = result["shadow_benchmark"]
        self.assertEqual(bench["inference_backend"], "onnx")
        self.assertEqual(bench["documents_evaluated"], 10)
        self.assertGreaterEqual(bench["roc_auc_after"], 0.75)
        self.assertLessEqual(bench["fpr_at_95_tpr_after"], 0.60)
        self.assertTrue(bench["zero_regression_verified"])

        self.assertTrue(os.path.isfile(self.eval_json_path))
        self.assertTrue(os.path.isfile(self.report_md_path))
        with open(self.report_md_path, "r", encoding="utf-8") as f:
            report_text = f.read()
        self.assertIn("\\begin{table}", report_text)
        self.assertIsNone(EMOJI_RE.search(report_text))

    def test_quarantine_isolates_stem_that_induces_benchmark_regression(self):
        evaluator = ContinuousLearningEvaluator(
            staged_dir=self.staged_dir,
            benchmark_path=os.path.join(PROJECT_ROOT, "data", "cross_domain_benchmark.json"),
            lexicon_path=self.lexicon_path,
            buffer_path=self.buffer_path,
            eval_output_path=self.eval_json_path,
            report_output_path=self.report_md_path,
        )
        synthetic_benchmark = [
            {
                "id": "doc_h1",
                "domain": "news",
                "text": "Ақтөбеде өткен аймақтық жәрмеңкеде жергілікті өндірушілер өз өнімдерін ұсынды.",
                "label": 0,
                "generator": "human",
            },
            {
                "id": "doc_ai1",
                "domain": "news",
                "text": "Сонымен қатар, қорытындылай келе маңызды рөл атқарады және болып табылады.",
                "label": 1,
                "generator": "GPT-4o",
            },
        ]

        # Inject a custom scorer hook where stem "токсик_стем" forces a false positive on human doc
        def mock_score_fn(overlay_obj, records):
            if "токсик_стем" in overlay_obj.custom_lexicon:
                return [0, 1], [0.9995, 0.9995]
            return [0, 1], [0.05, 0.9995]

        candidates = {
            "официант": {"harmony": "hard", "coda": "voiceless"},
            "токсик_стем": {"harmony": "hard", "coda": "voiced"},
        }
        accepted, quarantined = evaluator.quarantine_regressing_stems(
            candidates,
            synthetic_benchmark,
            custom_scorer=mock_score_fn,
        )
        self.assertIn("официант", accepted)
        self.assertNotIn("токсик_стем", accepted)
        self.assertEqual(len(quarantined), 1)
        self.assertEqual(quarantined[0]["stem"], "токсик_стем")

    def test_zero_emojis_in_continuous_evaluator(self):
        eval_path = os.path.join(PROJECT_ROOT, "models", "continuous_evaluator.py")
        self.assertTrue(os.path.isfile(eval_path), f"File {eval_path} must exist")
        with open(eval_path, "r", encoding="utf-8") as f:
            content = f.read()
        emojis_found = EMOJI_RE.findall(content)
        self.assertEqual(emojis_found, [], f"Decorative emojis detected: {emojis_found}")



class TestTask5ContinuousLearningCLIRunner(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.lexicon_path = os.path.join(self.tmpdir.name, "discovered_lexicon.json")
        self.buffer_path = os.path.join(self.tmpdir.name, "sentinel_buffer.json")
        self.audit_path = os.path.join(self.tmpdir.name, "sentinel_audit.json")
        self.eval_path = os.path.join(self.tmpdir.name, "continuous_learning_eval.json")
        self.report_path = os.path.join(self.tmpdir.name, "report.md")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_end_to_end_pipeline_on_real_staged_batches(self):
        real_staged_dir = os.path.join(PROJECT_ROOT, "data", "threads_staged")
        if not os.path.isdir(real_staged_dir):
            self.skipTest("Local-only gitignored data/threads_staged is not present")
        real_benchmark_path = os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_cross_domain.json")

        summary = run_continuous_learning_pipeline(
            staged_dir=real_staged_dir,
            benchmark_path=real_benchmark_path,
            lexicon_path=self.lexicon_path,
            buffer_path=self.buffer_path,
            audit_path=self.audit_path,
            eval_output_path=self.eval_path,
            report_output_path=self.report_path,
            use_onnx=True,
            dry_run_benchmark=True,
        )

        self.assertEqual(summary["sentinel_stats"]["batches_processed"], 2)
        self.assertEqual(summary["sentinel_stats"]["comments_scored"], 29)
        self.assertEqual(
            summary["sentinel_stats"]["human_accepted"] + summary["sentinel_stats"]["ai_spam_rejected"],
            29,
        )
        # Hardened Task 1 promotion gates + RegressionGuard prevent single-post native mispromotions
        self.assertEqual(summary["sentinel_stats"]["promoted_stems"], [])
        self.assertGreaterEqual(summary["sentinel_stats"]["pending_buffer_size"], 50)

        self.assertTrue(os.path.isfile(self.lexicon_path))
        self.assertTrue(os.path.isfile(self.buffer_path))
        self.assertTrue(os.path.isfile(self.eval_path))
        self.assertTrue(os.path.isfile(self.report_path))

        eval_res = summary["evaluation"]
        self.assertEqual(eval_res["inference_backend"], "onnx")
        self.assertAlmostEqual(eval_res["calibrated_threshold"], 0.30, delta=0.15)
        self.assertTrue(eval_res["shadow_benchmark"]["zero_regression_verified"])
        self.assertEqual(eval_res["shadow_benchmark"]["documents_evaluated"], 10)
        self.assertGreaterEqual(eval_res["shadow_benchmark"]["roc_auc_after"], 0.75)
        self.assertLessEqual(eval_res["shadow_benchmark"]["fpr_at_95_tpr_after"], 0.60)
        self.assertTrue(math.isfinite(eval_res["social_adaptation"]["delta_gate"]))

    def test_end_to_end_pipeline_promotes_clean_loanwords_with_active_onnx(self):
        staged_dir = os.path.join(self.tmpdir.name, "social_staged_clean")
        os.makedirs(staged_dir, exist_ok=True)
        batch_a = {
            "batch_id": "batch_a",
            "verified": True,
            "items": [
                {
                    "comment_id": "c1",
                    "post_id": "p1",
                    "verified": True,
                    "discarded": False,
                    "text_anonymized": "Кеше кафеде официанттан мәзірді сұрап, тапсырыс бердік.",
                },
                {
                    "comment_id": "c2",
                    "post_id": "p2",
                    "verified": True,
                    "discarded": False,
                    "text_anonymized": "Бізге қызмет көрсеткен официантты бәріміз мақтадық.",
                },
            ],
        }
        batch_b = {
            "batch_id": "batch_b",
            "verified": True,
            "items": [
                {
                    "comment_id": "c3",
                    "post_id": "p3",
                    "verified": True,
                    "discarded": False,
                    "text_anonymized": "Жаңа официантпен сөйлесіп, шотты тез жаптық.",
                },
                {
                    "comment_id": "c4",
                    "post_id": "p4",
                    "verified": True,
                    "discarded": False,
                    "text_anonymized": "Достармен кринжден шаршап, жақсы демалдық.",
                },
            ],
        }
        for name, payload in [("batch_001.json", batch_a), ("batch_002.json", batch_b)]:
            with open(os.path.join(staged_dir, name), "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)

        summary = run_continuous_learning_pipeline(
            staged_dir=staged_dir,
            benchmark_path=os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_cross_domain.json"),
            lexicon_path=self.lexicon_path,
            buffer_path=self.buffer_path,
            audit_path=self.audit_path,
            eval_output_path=self.eval_path,
            report_output_path=self.report_path,
            use_onnx=True,
            dry_run_benchmark=True,
        )

        self.assertIn("официант", summary["sentinel_stats"]["promoted_stems"])
        eval_res = summary["evaluation"]
        self.assertEqual(eval_res["inference_backend"], "onnx")
        self.assertGreater(eval_res["social_adaptation"]["oov_reduction_count"], 0)
        self.assertTrue(eval_res["shadow_benchmark"]["zero_regression_verified"])

    def test_zero_emojis_in_cli_runner(self):
        cli_path = os.path.join(PROJECT_ROOT, "scripts", "run_continuous_learning.py")
        self.assertTrue(os.path.isfile(cli_path), f"File {cli_path} must exist")
        with open(cli_path, "r", encoding="utf-8") as f:
            content = f.read()
        emojis_found = EMOJI_RE.findall(content)
        self.assertEqual(emojis_found, [], f"Decorative emojis detected: {emojis_found}")


if __name__ == "__main__":
    unittest.main()
