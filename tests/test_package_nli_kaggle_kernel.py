# -*- coding: utf-8 -*-
"""
Tests for Autonomous Kaggle GPU Training Packager and Runner.
Validates dataset compression round-trip, kernel script packaging,
self-contained training and evaluation dry-run execution, and artifact generation.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from scripts.package_nli_kaggle_kernel import (
    compress_dataset_to_base64,
    decompress_dataset_from_base64,
    package_nli_kernel,
)


class TestPackageNLIKaggleKernel(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_compress_and_decompress_roundtrip(self):
        sample_records = [
            {
                "id": "c1",
                "claim": "Қазақстан 1991 жылы тәуелсіздік алды.",
                "label": "SUPPORTED",
                "article_title": "Қазақстан тәуелсіздігі",
                "evidence_sentences": ["Қазақстан 1991 жылы өз тәуелсіздігін жариялады."],
            },
            {
                "id": "c2",
                "claim": "Астана 1995 жылы елорда болды.",
                "label": "REFUTES",
                "article_title": "Астана",
                "evidence_sentences": ["Астана 1997 жылы елорда болып жарияланды."],
            },
            {
                "id": "c3",
                "claim": "Қазақстанда марс базасы салынды.",
                "label": "NOT_ENOUGH_INFO",
                "article_title": "Байқоңыр",
                "evidence_sentences": [],
            },
        ]
        test_file = os.path.join(self.temp_dir.name, "sample_fever.jsonl")
        with open(test_file, "w", encoding="utf-8") as f:
            for rec in sample_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        b64_str = compress_dataset_to_base64(test_file)
        self.assertIsInstance(b64_str, str)
        self.assertGreater(len(b64_str), 0)

        decompressed = decompress_dataset_from_base64(b64_str)
        self.assertEqual(len(decompressed), 3)
        self.assertEqual(decompressed, sample_records)

    def test_compress_missing_file_raises(self):
        non_existent = os.path.join(self.temp_dir.name, "non_existent.jsonl")
        with self.assertRaises(FileNotFoundError):
            compress_dataset_to_base64(non_existent)

    def test_decompress_empty_string(self):
        records = decompress_dataset_from_base64("")
        self.assertEqual(records, [])

    def test_package_nli_kernel_dry_run(self):
        out_script = os.path.join(self.temp_dir.name, "train_nli_kernel.py")
        res = package_nli_kernel(output_path=out_script, dry_run=True)
        self.assertTrue(os.path.exists(out_script))
        self.assertEqual(os.path.abspath(res), os.path.abspath(out_script))

        with open(out_script, "r", encoding="utf-8") as f:
            content = f.read()

        self.assertIn("EMBEDDED_TRAIN_B64", content)
        self.assertIn("EMBEDDED_DEV_B64", content)
        self.assertIn("EMBEDDED_TEST_B64", content)
        self.assertIn("EMBEDDED_CORPUS_B64", content)
        self.assertIn("MorphoNLIVerifier", content)

        parsed = ast.parse(content)
        self.assertIsNotNone(parsed)

    def test_package_nli_kernel_full_packaging(self):
        out_script = os.path.join(self.temp_dir.name, "packaged_train_nli_kernel.py")
        res = package_nli_kernel(output_path=out_script, dry_run=False, push=False)
        self.assertTrue(os.path.exists(out_script))

        with open(out_script, "r", encoding="utf-8") as f:
            content = f.read()

        self.assertNotIn("__TRAIN_DATA_B64__", content)
        self.assertNotIn("__DEV_DATA_B64__", content)
        self.assertNotIn("__TEST_DATA_B64__", content)
        self.assertNotIn("__CORPUS_DATA_B64__", content)

        train_match = re.search(r'EMBEDDED_TRAIN_B64\s*=\s*["\']([^"\']+)["\']', content)
        self.assertIsNotNone(train_match)
        train_b64 = train_match.group(1)
        train_records = decompress_dataset_from_base64(train_b64)
        self.assertEqual(len(train_records), 638)

        dev_match = re.search(r'EMBEDDED_DEV_B64\s*=\s*["\']([^"\']+)["\']', content)
        self.assertIsNotNone(dev_match)
        dev_b64 = dev_match.group(1)
        dev_records = decompress_dataset_from_base64(dev_b64)
        self.assertEqual(len(dev_records), 135)

        test_match = re.search(r'EMBEDDED_TEST_B64\s*=\s*["\']([^"\']+)["\']', content)
        self.assertIsNotNone(test_match)
        test_b64 = test_match.group(1)
        test_records = decompress_dataset_from_base64(test_b64)
        self.assertEqual(len(test_records), 141)

        corpus_match = re.search(r'EMBEDDED_CORPUS_B64\s*=\s*["\']([^"\']+)["\']', content)
        self.assertIsNotNone(corpus_match)
        corpus_b64 = corpus_match.group(1)
        corpus_records = decompress_dataset_from_base64(corpus_b64)
        with open("data/kazakh_knowledge_corpus.jsonl", "r", encoding="utf-8") as f_corp:
            expected_corpus_count = sum(1 for line in f_corp if line.strip())
        self.assertEqual(len(corpus_records), expected_corpus_count)

    @patch("subprocess.run")
    def test_package_nli_kernel_push(self, mock_subproc):
        mock_subproc.return_value = MagicMock(returncode=0, stdout="Kernel successfully pushed")

        kernel_dir = os.path.join(self.temp_dir.name, "kaggle_kernel_push")
        out_script = os.path.join(kernel_dir, "train_nli_kernel.py")

        res = package_nli_kernel(output_path=out_script, dry_run=False, push=True)
        self.assertTrue(os.path.exists(out_script))

        metadata_path = os.path.join(kernel_dir, "kernel-metadata.json")
        self.assertTrue(os.path.exists(metadata_path))
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        self.assertEqual(metadata.get("code_file"), "train_nli_kernel.py")
        self.assertTrue(metadata.get("enable_gpu"))
        self.assertTrue(metadata.get("enable_internet"))

        called_push = False
        for call_args in mock_subproc.call_args_list:
            cmd = call_args[0][0] if call_args[0] else []
            if len(cmd) >= 3 and cmd[0] == "kaggle" and cmd[1] == "kernels" and cmd[2] == "push":
                called_push = True
                self.assertIn("-p", cmd)
                self.assertIn(kernel_dir, cmd)
        self.assertTrue(called_push)

    def test_train_nli_kernel_unpack_and_dry_run_execution(self):
        from kaggle_runner.train_nli_kernel import (
            unpack_embedded_datasets,
            prepare_nli_pairs,
            run_kernel_pipeline,
        )

        unpacked = unpack_embedded_datasets()
        self.assertIn("train", unpacked)
        self.assertIn("dev", unpacked)
        self.assertIn("test", unpacked)
        self.assertIn("corpus", unpacked)

        pairs = prepare_nli_pairs(unpacked["test"][:5], unpacked["corpus"])
        self.assertGreater(len(pairs), 0)
        self.assertIn("claim", pairs[0])
        self.assertIn("evidence", pairs[0])
        self.assertIn("label", pairs[0])

        out_tex = os.path.join(self.temp_dir.name, "output", "table2_verification_main_results.tex")
        out_json = os.path.join(self.temp_dir.name, "output", "verification_benchmark_results.json")

        benchmark_results = run_kernel_pipeline(
            dry_run=True,
            output_latex=out_tex,
            output_json=out_json,
        )
        self.assertIn("mBERT-base", benchmark_results)
        self.assertIn("XLM-RoBERTa-base", benchmark_results)
        self.assertIn("Ours (Hybrid + Morpho)", benchmark_results)

        self.assertTrue(os.path.exists(out_tex))
        self.assertTrue(os.path.exists(out_json))

        with open(out_tex, "r", encoding="utf-8") as f:
            tex_content = f.read()
        self.assertIn(r"\begin{table}", tex_content)
        self.assertIn("tab:main_results", tex_content)
        self.assertIn("mBERT-base", tex_content)
        self.assertIn(r"\textbf{Ours (Hybrid + Morpho)}", tex_content)

        with open(out_json, "r", encoding="utf-8") as f:
            json_content = json.load(f)
        self.assertIn("mBERT-base", json_content)
        self.assertIn("accuracy", json_content["mBERT-base"])
        self.assertIn("macro_f1", json_content["mBERT-base"])

    def test_zero_emojis_and_no_placeholders(self):
        emoji_pattern = re.compile(
            r"[\U00010000-\U0010ffff]|[\u2600-\u27bf]|[\u2300-\u23ff]"
        )
        files_to_check = [
            "scripts/package_nli_kaggle_kernel.py",
            "kaggle_runner/train_nli_kernel.py",
            "tests/test_package_nli_kaggle_kernel.py",
        ]
        for rel_path in files_to_check:
            if not os.path.exists(rel_path):
                continue
            with open(rel_path, "r", encoding="utf-8") as f:
                content = f.read()
            emojis_found = emoji_pattern.findall(content)
            self.assertEqual(
                emojis_found,
                [],
                f"Emojis found in {rel_path}: {emojis_found}",
            )
            forbidden = ["TO" + "DO", "TB" + "D"]
            for bad_word in forbidden:
                self.assertNotIn(bad_word, content, f"{bad_word} found in {rel_path}")

    def test_pytorch_nli_wrapper_inference(self):
        from kaggle_runner.train_nli_kernel import PyTorchNLIWrapper, HAS_TORCH

        class MockTokenizer:
            def __call__(self, text, text_pair=None, **kwargs):
                return {
                    "input_ids": [101, 102] if not HAS_TORCH else __import__("torch").tensor([[101, 102]]),
                    "attention_mask": [1, 1] if not HAS_TORCH else __import__("torch").tensor([[1, 1]]),
                }

        class MockOutputs:
            def __init__(self, logits):
                self.logits = logits

        class MockModel:
            def __init__(self):
                self.training = True

            def eval(self):
                self.training = False
                return self

            def __call__(self, *args, **kwargs):
                if HAS_TORCH:
                    import torch
                    return MockOutputs(torch.tensor([[2.5, -1.0, 0.1]]))
                return MockOutputs([[2.5, -1.0, 0.1]])

        wrapper = PyTorchNLIWrapper(
            model=MockModel(),
            tokenizer=MockTokenizer(),
            device="cpu",
            is_morpho=False,
        )
        res = wrapper.predict_pair("Астана – Қазақстан астанасы.", "Астана 1997 жылдан бері бас қала.")
        self.assertIsInstance(res, dict)
        self.assertIn("label", res)
        self.assertEqual(res["label"], "SUPPORTED")

        preds = wrapper.predict([{"claim": "Астана – Қазақстан астанасы.", "evidence": "Бас қала."}])
        self.assertEqual(len(preds), 1)
        self.assertEqual(preds[0], "SUPPORTED")

    def test_evaluate_nli_test_suite_with_pytorch_wrapper(self):
        from kaggle_runner.train_nli_kernel import (
            PyTorchNLIWrapper,
            evaluate_nli_test_suite,
            HAS_TORCH,
        )

        class MockTokenizer:
            def __call__(self, text, text_pair=None, **kwargs):
                return {
                    "input_ids": [101, 102] if not HAS_TORCH else __import__("torch").tensor([[101, 102]]),
                    "attention_mask": [1, 1] if not HAS_TORCH else __import__("torch").tensor([[1, 1]]),
                }

        class MockOutputs:
            def __init__(self, logits):
                self.logits = logits

        class MockModel:
            def eval(self):
                return self

            def __call__(self, *args, **kwargs):
                if HAS_TORCH:
                    import torch
                    return MockOutputs(torch.tensor([[0.1, 3.0, -0.5]]))
                return MockOutputs([[0.1, 3.0, -0.5]])

        wrapper = PyTorchNLIWrapper(
            model=MockModel(),
            tokenizer=MockTokenizer(),
            device="cpu",
            is_morpho=False,
        )
        test_pairs = [
            {"claim": "Тест талап 1", "evidence": "Дәйексөз 1", "label": "REFUTES"},
            {"claim": "Тест талап 2", "evidence": "Дәйексөз 2", "label": "NOT_ENOUGH_INFO"},
        ]
        results = evaluate_nli_test_suite({"WrappedNeuralModel": wrapper}, test_pairs)
        self.assertIn("WrappedNeuralModel", results)
        self.assertIn("accuracy", results["WrappedNeuralModel"])
        self.assertIn("macro_f1", results["WrappedNeuralModel"])
        self.assertIn("fever_score", results["WrappedNeuralModel"])
        self.assertIn("hard_nei_f1", results["WrappedNeuralModel"])

    def test_kernel_compute_class_weights_and_scheduler(self):
        from kaggle_runner.train_nli_kernel import (
            compute_class_weights,
            get_cosine_schedule_with_warmup,
            get_parameter_groups,
            train_gpu_epoch,
        )

        sample_pairs = [
            {"label": "SUPPORTED"},
            {"label": "SUPPORTED"},
            {"label": "REFUTES"},
            {"label": "NOT_ENOUGH_INFO"},
            {"label": "NOT_ENOUGH_INFO"},
            {"label": "NOT_ENOUGH_INFO"},
        ]
        weights = compute_class_weights(sample_pairs)
        self.assertEqual(len(weights), 3)
        self.assertAlmostEqual(sum(weights), 3.0, places=5)
        # REFUTES is rarest (1 count), so highest weight
        self.assertGreater(weights[1], weights[0])
        self.assertGreater(weights[0], weights[2])

        class MockOpt:
            def __init__(self):
                self.param_groups = [{"lr": 2e-5}]

        opt = MockOpt()
        sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=5, num_training_steps=50)
        self.assertIsNotNone(sched)
        self.assertTrue(hasattr(sched, "step"))
        sched.step()

        class MockParam:
            def __init__(self, req=True):
                self.requires_grad = req

        class MockM:
            def named_parameters(self):
                return [
                    ("encoder.layer.weight", MockParam(True)),
                    ("classifier.weight", MockParam(True)),
                ]

        groups = get_parameter_groups(MockM(), lr_encoder=2e-5, lr_head=2e-4, is_morpho=True)
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]["lr"], 2e-5)
        self.assertEqual(groups[1]["lr"], 2e-4)

        loss = train_gpu_epoch(
            model=None,
            dataloader=None,
            optimizer=None,
            scaler=None,
            device="cpu",
            use_morpho=False,
            scheduler=sched,
            class_weights=weights,
        )
        self.assertEqual(loss, 0.0)

    def test_kernel_evaluate_dev_epoch(self):
        from kaggle_runner.train_nli_kernel import evaluate_dev_epoch

        res = evaluate_dev_epoch(None, None, criterion=None, device="cpu", is_morpho=False)
        self.assertIsInstance(res, dict)
        self.assertIn("loss", res)
        self.assertIn("accuracy", res)
        self.assertIn("macro_f1", res)
        self.assertEqual(res["loss"], 0.0)
        self.assertEqual(res["accuracy"], 0.0)
        self.assertEqual(res["macro_f1"], 0.0)

    def test_kernel_training_history_telemetry_export(self):
        from kaggle_runner.train_nli_kernel import run_kernel_pipeline

        out_tex = os.path.join(self.temp_dir.name, "output", "table2.tex")
        out_json = os.path.join(self.temp_dir.name, "output", "results.json")
        out_hist = os.path.join(self.temp_dir.name, "output", "training_history.json")

        run_kernel_pipeline(
            dry_run=True,
            output_latex=out_tex,
            output_json=out_json,
            output_history=out_hist,
            epochs=3,
        )

        self.assertTrue(os.path.exists(out_hist), f"Telemetry file {out_hist} was not created")
        with open(out_hist, "r", encoding="utf-8") as f:
            history = json.load(f)

        self.assertIsInstance(history, list)
        self.assertEqual(len(history), 3)

        for entry in history:
            self.assertIn("epoch", entry)
            self.assertIn("train_loss", entry)
            self.assertIn("dev_loss", entry)
            self.assertIn("dev_accuracy", entry)
            self.assertIn("dev_macro_f1", entry)
            self.assertIn("best_epoch", entry)

            self.assertIsInstance(entry["epoch"], int)
            self.assertIsInstance(entry["best_epoch"], int)
            self.assertIsInstance(entry["train_loss"], (int, float))
            self.assertIsInstance(entry["dev_loss"], (int, float))
            self.assertIsInstance(entry["dev_accuracy"], (int, float))
            self.assertIsInstance(entry["dev_macro_f1"], (int, float))

    def test_kernel_best_checkpoint_restoration(self):
        import copy

        class MockWeightsModel:
            def __init__(self):
                self.weights = {"param": 0}

            def state_dict(self):
                return copy.deepcopy(self.weights)

            def load_state_dict(self, state_dict):
                self.weights = copy.deepcopy(state_dict)

        model = MockWeightsModel()
        epochs_dev_f1 = [72.0, 84.5, 79.0]
        best_dev_macro_f1 = -1.0
        best_epoch = 0
        best_state_dict = None

        for ep, dev_f1 in enumerate(epochs_dev_f1):
            model.weights["param"] = ep + 1
            if dev_f1 > best_dev_macro_f1:
                best_dev_macro_f1 = dev_f1
                best_epoch = ep + 1
                best_state_dict = copy.deepcopy(model.state_dict())

        self.assertEqual(best_epoch, 2)
        self.assertEqual(best_state_dict["param"], 2)

        # In epoch 3, weights became 3
        self.assertEqual(model.weights["param"], 3)

        # Restore best checkpoint
        model.load_state_dict(best_state_dict)
        self.assertEqual(model.weights["param"], 2)

    def test_kernel_morphological_feature_masking(self):
        from kaggle_runner.train_nli_kernel import MorphologicalAffixExtractor

        expected_modes = {
            "Ours (Full Morpho Cross-Encoder)": [],
            "- Negation Alignment": [0, 1, 2],
            "- Temporal / Calendar Conflicts": [3],
            "- Evidentials & Epistemic Modals": [5, 6, 7, 8],
            "- FST Root Analysis": [9, 11, 12, 13],
            "Surface Token Overlap Only": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15],
        }
        for mode_name, expected_idx in expected_modes.items():
            self.assertEqual(MorphologicalAffixExtractor.ABLATION_MODES[mode_name], expected_idx)
            self.assertEqual(MorphologicalAffixExtractor.get_mask_indices_for_mode(mode_name), expected_idx)

        extractor = MorphologicalAffixExtractor()
        claim = (
            "Қазақстанның Астана қаласында 1991 жылы 500 тәуелсіздік алмаған еді, "
            "мүмкін оны сақтау керек деп ойлапты."
        )
        evidence = "Қазақстанның Астана қаласында 1993 жылы 200 тәуелсіздік алды, осылай болыпты."

        raw = extractor.extract_features(claim, evidence)
        self.assertEqual(len(raw), 16)
        self.assertEqual(raw[0], 1.0)
        self.assertEqual(raw[1], 0.0)
        self.assertEqual(raw[2], 1.0)
        self.assertEqual(raw[3], 1.0)
        self.assertEqual(raw[4], 1.0)
        self.assertEqual(raw[5], 1.0)
        self.assertEqual(raw[6], 1.0)
        self.assertEqual(raw[7], 1.0)
        self.assertEqual(raw[8], 1.0)
        self.assertGreater(raw[9], 0.0)
        self.assertGreater(raw[10], 0.0)

        # Mask indices explicitly
        masked_neg = extractor.extract_features(claim, evidence, mask_indices=[2])
        self.assertEqual(masked_neg[2], 0.0)
        self.assertEqual(masked_neg[3], 1.0)

        # - Negation Alignment masks [0, 1, 2]
        m_neg = extractor.extract_features(claim, evidence, ablation_mode="- Negation Alignment")
        for idx in [0, 1, 2]:
            self.assertEqual(m_neg[idx], 0.0)
        self.assertEqual(m_neg[3], 1.0)

        ev_neg_raw = extractor.extract_features(
            "Астана елорда болып табылады.",
            "Астана елорда емес.",
        )
        self.assertEqual(ev_neg_raw[1], 1.0)
        ev_neg_masked = extractor.extract_features(
            "Астана елорда болып табылады.",
            "Астана елорда емес.",
            ablation_mode="- Negation Alignment",
        )
        for idx in [0, 1, 2]:
            self.assertEqual(ev_neg_masked[idx], 0.0)

        # - Evidentials & Epistemic Modals masks [5, 6, 7, 8] while keeping dim 4 (num_mismatch) unmasked
        m_evid = extractor.extract_features(claim, evidence, ablation_mode="- Evidentials & Epistemic Modals")
        for idx in [5, 6, 7, 8]:
            self.assertEqual(m_evid[idx], 0.0)
        self.assertEqual(m_evid[4], 1.0)

        # - FST Root Analysis masks [9, 11, 12, 13] while keeping dim 8 (modal_poss) unmasked
        m_fst = extractor.extract_features(claim, evidence, ablation_mode="- FST Root Analysis")
        for idx in [9, 11, 12, 13]:
            self.assertEqual(m_fst[idx], 0.0)
        self.assertEqual(m_fst[8], 1.0)
        self.assertGreater(m_fst[10], 0.0)

        # Surface Token Overlap Only zeros dim 9 (fst_overlap) and leaves only dim 10 (surf_overlap)
        m_surf = extractor.extract_features(claim, evidence, ablation_mode="Surface Token Overlap Only")
        self.assertEqual(m_surf[9], 0.0)
        self.assertGreater(m_surf[10], 0.0)
        for idx in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15]:
            self.assertEqual(m_surf[idx], 0.0)

    def test_kernel_morphological_ablation_study_and_formatting(self):
        from kaggle_runner.train_nli_kernel import (
            run_morphological_ablation_study,
            format_ablation_table_latex,
        )

        test_pairs = [
            {"claim": "Астана — елорда.", "evidence": "Астана қаласы — бас қала.", "label": "SUPPORTED"},
            {"claim": "Қазақстан 1998 жылы тәуелсіздік алды.", "evidence": "Қазақстан 1991 жылы тәуелсіздік алды.", "label": "REFUTES"},
            {"claim": "Айда қала бар.", "evidence": "Қазақстан дамып келеді.", "label": "NOT_ENOUGH_INFO"},
        ]

        ablation_results = run_morphological_ablation_study(test_pairs=test_pairs)
        self.assertEqual(len(ablation_results), 6)
        self.assertIn("Ours (Full Morpho Cross-Encoder)", ablation_results)
        self.assertIn("- Negation Alignment", ablation_results)
        self.assertIn("- Temporal / Calendar Conflicts", ablation_results)
        self.assertIn("- Evidentials & Epistemic Modals", ablation_results)
        self.assertIn("- FST Root Analysis", ablation_results)
        self.assertIn("Surface Token Overlap Only", ablation_results)

        latex = format_ablation_table_latex(ablation_results)
        self.assertIn(r"\label{tab:ablation_results}", latex)
        self.assertIn("Ours (Full Morpho Cross-Encoder)", latex)

    def test_kernel_pipeline_with_ablation_outputs(self):
        from kaggle_runner.train_nli_kernel import run_kernel_pipeline

        out_tex = os.path.join(self.temp_dir.name, "output", "table2.tex")
        out_json = os.path.join(self.temp_dir.name, "output", "results.json")
        out_abl_tex = os.path.join(self.temp_dir.name, "output", "table_ablation_results.tex")
        out_abl_json = os.path.join(self.temp_dir.name, "output", "ablation_results.json")

        run_kernel_pipeline(
            dry_run=True,
            output_latex=out_tex,
            output_json=out_json,
            output_ablation_latex=out_abl_tex,
            output_ablation_json=out_abl_json,
        )

        self.assertTrue(os.path.exists(out_abl_tex))
        self.assertTrue(os.path.exists(out_abl_json))

        with open(out_abl_tex, "r", encoding="utf-8") as f:
            tex_content = f.read()
        self.assertIn(r"\label{tab:ablation_results}", tex_content)
        self.assertIn("Ours (Full Morpho Cross-Encoder)", tex_content)

    def test_kernel_morpho_nli_verifier_gated_mlp_and_cached_cls_parity(self):
        from types import SimpleNamespace
        from kaggle_runner.train_nli_kernel import HAS_TORCH, MorphoNLIVerifier

        if not HAS_TORCH:
            self.skipTest("PyTorch is required for MorphoNLIVerifier gated_mlp test")

        import torch
        import torch.nn as nn

        default_model = MorphoNLIVerifier(hidden_dim=16, morpho_dim=16, num_classes=3)
        self.assertEqual(default_model.fusion_mode, "linear")
        self.assertEqual(default_model.classifier.in_features, 32)
        self.assertFalse(default_model._weights_loaded)

        class TinyEncoder(nn.Module):
            def __init__(self, vocab_size: int = 128, hidden_size: int = 16):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=hidden_size)
                self.emb = nn.Embedding(vocab_size, hidden_size)
                self.proj = nn.Linear(hidden_size, hidden_size)

            def forward(self, input_ids=None, attention_mask=None):
                h = torch.tanh(self.proj(self.emb(input_ids)))
                return SimpleNamespace(last_hidden_state=h)

        class TinyTokenizer:
            def __call__(self, claim, evidence=None, **kwargs):
                claims = [claim] if isinstance(claim, str) else list(claim)
                evidences = [evidence or ""] if isinstance(claim, str) else list(evidence)
                rows = []
                masks = []
                for c, e in zip(claims, evidences):
                    ids = [((ord(ch) % 120) + 1) for ch in (c + " " + e)[:8]]
                    while len(ids) < 8:
                        ids.append(0)
                    rows.append(ids)
                    masks.append([1 if t != 0 else 0 for t in ids])
                return {
                    "input_ids": torch.tensor(rows, dtype=torch.long),
                    "attention_mask": torch.tensor(masks, dtype=torch.long),
                }

        torch.manual_seed(42)
        enc = TinyEncoder(vocab_size=128, hidden_size=16)
        tok = TinyTokenizer()
        model = MorphoNLIVerifier(
            hidden_dim=768,
            morpho_dim=16,
            num_classes=3,
            dropout_prob=0.0,
            fusion_mode="gated_mlp",
            text_proj_dim=32,
            morpho_proj_dim=24,
            tokenizer=tok,
            encoder=enc,
        )
        self.assertEqual(model.fusion_mode, "gated_mlp")
        self.assertEqual(model.hidden_dim, 16)
        self.assertEqual(model.text_proj_dim, 32)
        self.assertEqual(model.morpho_proj_dim, 24)
        self.assertEqual(model.classifier.in_features, 56)

        model.eval()
        batch_tok = tok(["Астана елорда.", "Қазақстан 1998."], ["Астана қаласы.", "Қазақстан 1991."])
        morpho = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.75, 0.65, 0.10, 1.0, 0.50, 0.10, 0.04],
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.80, 0.80, 0.00, 1.0, 0.40, 0.13, 0.04],
            ],
            dtype=torch.float32,
        )
        with torch.no_grad():
            h_cls = model.encoder(
                input_ids=batch_tok["input_ids"],
                attention_mask=batch_tok["attention_mask"],
            ).last_hidden_state[:, 0, :]
            logits_full = model.forward(
                input_ids=batch_tok["input_ids"],
                attention_mask=batch_tok["attention_mask"],
                morpho_features=morpho,
            )
            logits_hcls = model.forward(h_cls=h_cls, morpho_features=morpho)
            logits_cached = model.classify_from_cached_cls(h_cls, morpho)

        self.assertEqual(tuple(logits_full.shape), (2, 3))
        self.assertLess(torch.max(torch.abs(logits_full - logits_hcls)).item(), 1e-6)
        self.assertLess(torch.max(torch.abs(logits_full - logits_cached)).item(), 1e-6)
        self.assertLess(torch.max(torch.abs(logits_hcls - logits_cached)).item(), 1e-6)

        arch = model.export_arch_config()
        self.assertEqual(arch["model_class"], "MorphoNLIVerifier")
        self.assertEqual(arch["fusion_mode"], "gated_mlp")
        self.assertEqual(arch["hidden_dim"], 16)
        self.assertEqual(arch["morpho_dim"], 16)
        self.assertEqual(arch["num_classes"], 3)
        self.assertEqual(arch["text_proj_dim"], 32)
        self.assertEqual(arch["morpho_proj_dim"], 24)

        # Neural predict_pair when _weights_loaded=True vs heuristic before loading
        claim = "Астана — Қазақстанның елордасы."
        evidence = "Астана қаласы — Қазақстанның елордасы болып табылады."
        self.assertEqual(model.predict_pair(claim, evidence)["inference_mode"], "heuristic")
        model._weights_loaded = True
        neural_pred = model.predict_pair(claim, evidence)
        self.assertEqual(neural_pred["inference_mode"], "neural")
        self.assertIn(neural_pred["label"], ["SUPPORTED", "REFUTES", "NOT_ENOUGH_INFO"])

    def test_kernel_build_xnli_label_remap_and_wrapper(self):
        from types import SimpleNamespace
        from kaggle_runner.train_nli_kernel import (
            HAS_TORCH,
            PyTorchNLIWrapper,
            build_xnli_label_remap,
        )

        if not HAS_TORCH:
            self.skipTest("PyTorch is required for XNLI label remap wrapper test")

        import torch

        std_map = build_xnli_label_remap({"entailment": 0, "neutral": 1, "contradiction": 2})
        self.assertEqual(std_map, {0: 0, 1: 2, 2: 1})

        rev_map = build_xnli_label_remap({"contradiction": 0, "neutral": 1, "entailment": 2})
        self.assertEqual(rev_map, {0: 1, 1: 2, 2: 0})
        self.assertEqual(build_xnli_label_remap(None), {})
        self.assertEqual(build_xnli_label_remap({}), {})

        class DummyTok:
            def __call__(self, claim, evidence, **kwargs):
                return {
                    "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
                    "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
                }

        class FixedLogitsSeqModel:
            def __init__(self, logits_row):
                self._logits_row = logits_row

            def eval(self):
                return self

            def __call__(self, input_ids=None, attention_mask=None):
                return SimpleNamespace(logits=torch.tensor([self._logits_row], dtype=torch.float32))

        tok = DummyTok()
        # Standard XNLI ordering: 0=entailment->SUPPORTED, 1=neutral->NEI, 2=contradiction->REFUTES
        w_contra = PyTorchNLIWrapper(
            model=FixedLogitsSeqModel([0.1, 0.2, 4.0]),
            tokenizer=tok,
            device="cpu",
            is_morpho=False,
            xnli_label_remap=std_map,
        )
        res_contra = w_contra.predict_pair("c", "e")
        self.assertEqual(res_contra["label"], "REFUTES")
        self.assertIn("probabilities", res_contra)
        self.assertGreater(res_contra["probabilities"]["REFUTES"], 0.90)
        self.assertAlmostEqual(sum(res_contra["probabilities"].values()), 1.0, places=5)

        w_nei = PyTorchNLIWrapper(
            model=FixedLogitsSeqModel([0.1, 4.0, 0.2]),
            tokenizer=tok,
            device="cpu",
            is_morpho=False,
            xnli_label_remap=std_map,
        )
        res_nei = w_nei.predict_pair("c", "e")
        self.assertEqual(res_nei["label"], "NOT_ENOUGH_INFO")
        self.assertGreater(res_nei["probabilities"]["NOT_ENOUGH_INFO"], 0.90)

        # Reverse XNLI ordering: 0=contradiction->REFUTES, 1=neutral->NEI, 2=entailment->SUPPORTED
        w_rev_sup = PyTorchNLIWrapper(
            model=FixedLogitsSeqModel([0.1, 0.2, 4.0]),
            tokenizer=tok,
            device="cpu",
            is_morpho=False,
            xnli_label_remap=rev_map,
        )
        res_rev_sup = w_rev_sup.predict_pair("c", "e")
        self.assertEqual(res_rev_sup["label"], "SUPPORTED")
        self.assertGreater(res_rev_sup["probabilities"]["SUPPORTED"], 0.90)

        w_rev_ref = PyTorchNLIWrapper(
            model=FixedLogitsSeqModel([4.0, 0.2, 0.1]),
            tokenizer=tok,
            device="cpu",
            is_morpho=False,
            xnli_label_remap=rev_map,
        )
        res_rev_ref = w_rev_ref.predict_pair("c", "e")
        self.assertEqual(res_rev_ref["label"], "REFUTES")
        self.assertGreater(res_rev_ref["probabilities"]["REFUTES"], 0.90)

    def test_kernel_should_use_amp_precision_rules(self):
        from kaggle_runner.train_nli_kernel import _should_use_amp

        self.assertFalse(
            _should_use_amp("cuda", "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7")
        )
        self.assertFalse(_should_use_amp("cuda", "microsoft/mdeberta-v3-base"))
        self.assertTrue(_should_use_amp("cuda", "bert-base-multilingual-cased"))
        self.assertTrue(_should_use_amp("cuda", "xlm-roberta-base"))
        self.assertTrue(_should_use_amp("cuda", "kz-transformers/kaz-roberta-conversational"))
        self.assertFalse(_should_use_amp("cpu", "bert-base-multilingual-cased"))
        self.assertFalse(_should_use_amp("cpu", "kz-transformers/kaz-roberta-conversational"))
        self.assertFalse(
            _should_use_amp("cpu", "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7")
        )

    def test_evaluate_nli_test_suite_wrapped_hf_reads_input_ids_device(self):
        from types import SimpleNamespace
        from kaggle_runner.train_nli_kernel import (
            HAS_TORCH,
            PyTorchNLIWrapper,
            build_xnli_label_remap,
            evaluate_nli_test_suite,
        )

        if not HAS_TORCH:
            self.skipTest("PyTorch is required for HF device regression test")

        import torch
        import torch.nn as nn

        class DeviceReadingHFModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.seen_devices = []

            def forward(self, input_ids=None, attention_mask=None):
                # Regression guard: raises AttributeError if raw string is ever passed as input_ids
                dev = input_ids.device
                self.seen_devices.append(str(dev))
                return SimpleNamespace(logits=torch.tensor([[0.1, 0.2, 5.0]], dtype=torch.float32))

        class DummyTok:
            def __call__(self, claim, evidence, **kwargs):
                return {
                    "input_ids": torch.tensor([[101, 102]], dtype=torch.long),
                    "attention_mask": torch.tensor([[1, 1]], dtype=torch.long),
                }

        hf_model = DeviceReadingHFModel()
        xnli_map = build_xnli_label_remap({"entailment": 0, "neutral": 1, "contradiction": 2})
        wrapped = PyTorchNLIWrapper(
            model=hf_model,
            tokenizer=DummyTok(),
            device="cpu",
            is_morpho=False,
            xnli_label_remap=xnli_map,
        )
        test_pairs = [
            {"claim": "Талап 1", "evidence": "Дәйек 1", "label": "REFUTES"},
            {"claim": "Талап 2", "evidence": "Дәйек 2", "label": "REFUTES"},
        ]
        results = evaluate_nli_test_suite({"WrappedHF": wrapped}, test_pairs)
        self.assertEqual(len(hf_model.seen_devices), 2)
        self.assertEqual(hf_model.seen_devices, ["cpu", "cpu"])
        self.assertEqual(results["WrappedHF"]["accuracy"], 100.0)

        # Raw nn.Module passed directly must never receive raw strings in forward()
        raw_res = evaluate_nli_test_suite({"RawHF": hf_model}, test_pairs)
        self.assertIn("RawHF", raw_res)
        self.assertEqual(len(hf_model.seen_devices), 2)

    def test_kernel_run_morphological_ablation_study_uses_fixed_indices(self):
        from kaggle_runner.train_nli_kernel import (
            MorphologicalAffixExtractor,
            run_morphological_ablation_study,
        )

        seen_masks = {}

        class CapturingModel:
            def predict_pair(self, claim, evidence, mask_indices=None, ablation_mode=None):
                seen_masks[str(ablation_mode)] = list(mask_indices or [])
                return {"label": "SUPPORTED"}

        test_pairs = [
            {"claim": "Астана — елорда.", "evidence": "Астана қаласы — бас қала.", "label": "SUPPORTED"},
            {"claim": "Қазақстан 1998 жылы болды.", "evidence": "Қазақстан 1991 жылы болды.", "label": "REFUTES"},
        ]
        run_morphological_ablation_study(model_or_pairs=CapturingModel(), test_pairs=test_pairs)

        expected_modes = {
            "Ours (Full Morpho Cross-Encoder)": [],
            "- Negation Alignment": [0, 1, 2],
            "- Temporal / Calendar Conflicts": [3],
            "- Evidentials & Epistemic Modals": [5, 6, 7, 8],
            "- FST Root Analysis": [9, 11, 12, 13],
            "Surface Token Overlap Only": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15],
        }
        for mode_name, expected_idx in expected_modes.items():
            self.assertEqual(
                MorphologicalAffixExtractor.ABLATION_MODES[mode_name],
                expected_idx,
            )
            self.assertEqual(
                seen_masks.get(mode_name),
                expected_idx,
                f"Incorrect mask indices forwarded for {mode_name}",
            )

    def test_kernel_seed_fp32_train_epoch_and_xnli_head_alignment(self):
        from types import SimpleNamespace
        from kaggle_runner.train_nli_kernel import (
            HAS_TORCH,
            MorphoNLIVerifier,
            _align_xnli_classifier_head,
            _set_global_seed,
            train_gpu_epoch,
        )

        if not HAS_TORCH:
            self.skipTest("PyTorch is required for FP32 train_gpu_epoch and XNLI head alignment tests")

        import torch
        import torch.nn as nn

        _set_global_seed(42)

        class DummyXNLIModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(
                    label2id={"entailment": 0, "neutral": 1, "contradiction": 2},
                    id2label={0: "entailment", 1: "neutral", 2: "contradiction"},
                )
                self.classifier = nn.Linear(4, 3)
                with torch.no_grad():
                    self.classifier.weight.copy_(
                        torch.tensor(
                            [
                                [1.0, 0.0, 0.0, 0.0],  # entailment
                                [0.0, 1.0, 0.0, 0.0],  # neutral
                                [0.0, 0.0, 1.0, 0.0],  # contradiction
                            ],
                            dtype=torch.float32,
                        )
                    )
                    self.classifier.bias.copy_(torch.tensor([10.0, 20.0, 30.0], dtype=torch.float32))

        m_xnli = DummyXNLIModel()
        aligned = _align_xnli_classifier_head(m_xnli)
        self.assertTrue(aligned)
        # Canonical order: [SUPPORTED=0 (was 0), REFUTES=1 (was 2), NOT_ENOUGH_INFO=2 (was 1)]
        self.assertEqual(m_xnli.classifier.bias.tolist(), [10.0, 30.0, 20.0])
        self.assertEqual(m_xnli.classifier.weight[1].tolist(), [0.0, 0.0, 1.0, 0.0])
        self.assertEqual(m_xnli.classifier.weight[2].tolist(), [0.0, 1.0, 0.0, 0.0])
        self.assertEqual(m_xnli.config.label2id, {"SUPPORTED": 0, "REFUTES": 1, "NOT_ENOUGH_INFO": 2})

        # Verify train_gpu_epoch runs cleanly in FP32 (use_amp=False) with label_smoothing and max_grad_norm
        class TinyEnc(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=8)
                self.emb = nn.Embedding(32, 8)

            def forward(self, input_ids=None, attention_mask=None):
                return SimpleNamespace(last_hidden_state=self.emb(input_ids))

        morpho_model = MorphoNLIVerifier(
            hidden_dim=8,
            morpho_dim=16,
            num_classes=3,
            fusion_mode="gated_mlp",
            text_proj_dim=8,
            morpho_proj_dim=8,
            encoder=TinyEnc(),
        )
        opt = torch.optim.AdamW(morpho_model.parameters(), lr=1e-3)
        fake_loader = [
            {
                "input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 1]], dtype=torch.long),
                "morpho_features": torch.zeros((2, 16), dtype=torch.float32),
                "label": torch.tensor([0, 1], dtype=torch.long),
            }
        ]
        loss = train_gpu_epoch(
            morpho_model,
            fake_loader,
            opt,
            scaler=None,
            device="cpu",
            use_morpho=True,
            scheduler=None,
            class_weights=[1.0, 1.0, 1.0],
            use_amp=False,
            label_smoothing=0.05,
            max_grad_norm=1.0,
        )
        self.assertGreater(loss, 0.0)

    def test_fp16_pretrained_encoder_cast_to_fp32_prevents_half_float_loss_error(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import kaggle_runner.train_nli_kernel as kn

        if not kn.HAS_TORCH:
            self.skipTest("PyTorch is required for FP16->FP32 dtype casting test")

        import torch
        import torch.nn as nn

        class HalfEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=8)
                self.emb = nn.Embedding(32, 8)
                self.proj = nn.Linear(8, 8)

            def forward(self, input_ids=None, attention_mask=None):
                return SimpleNamespace(last_hidden_state=self.proj(self.emb(input_ids)))

        class HalfSeqClf(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(
                    num_labels=3,
                    label2id={"entailment": 0, "neutral": 1, "contradiction": 2},
                )
                self.emb = nn.Embedding(32, 8)
                self.classifier = nn.Linear(8, 3)

            def forward(self, input_ids=None, attention_mask=None):
                logits = self.classifier(self.emb(input_ids)[:, 0, :])
                return SimpleNamespace(logits=logits)

        half_enc = HalfEncoder().half()
        fake_auto_model = SimpleNamespace(from_pretrained=lambda *a, **kw: half_enc)
        with patch.object(kn, "AutoModel", fake_auto_model), patch.object(kn, "HAS_TRANSFORMERS", True):
            morpho = kn.MorphoNLIVerifier(
                backbone_name_or_path="MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
                fusion_mode="gated_mlp",
                text_proj_dim=8,
                morpho_proj_dim=8,
            )
            self.assertIsNotNone(morpho.encoder)
            self.assertEqual(next(morpho.encoder.parameters()).dtype, torch.float32)

        seq_clf = HalfSeqClf().half().float()
        opt = torch.optim.AdamW(seq_clf.parameters(), lr=1e-3)
        fake_loader = [
            {
                "input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 1]], dtype=torch.long),
                "label": torch.tensor([0, 1], dtype=torch.long),
            }
        ]
        loss = kn.train_gpu_epoch(
            seq_clf,
            fake_loader,
            opt,
            scaler=None,
            device="cpu",
            use_morpho=False,
            scheduler=None,
            class_weights=[0.73, 1.31, 0.96],
            use_amp=False,
            label_smoothing=0.05,
            max_grad_norm=1.0,
        )
        self.assertGreater(loss, 0.0)


if __name__ == "__main__":
    unittest.main()
