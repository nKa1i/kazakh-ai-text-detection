# -*- coding: utf-8 -*-
"""
tests/test_document_verifier.py: Integration tests for TrustworthyDocumentVerifier facade.
"""

import json
import os
import unittest
import warnings

from verification.evaluator import FEVEREvaluator
from verification.verifier import TrustworthyDocumentVerifier


class TestTrustworthyDocumentVerifier(unittest.TestCase):
    """Verifies end-to-end orchestration of AI detection and factual verification."""

    def setUp(self):
        self.verifier = TrustworthyDocumentVerifier()

    def test_verify_authentic_historical_document(self):
        text = "Қазақстан Республикасы 1991 жылы 16 желтоқсанда өз тәуелсіздігін ресми түрде жариялады."
        res = self.verifier.verify(text)
        self.assertIn(res.quadrant_verdict, ["Verified Human Fact", "Accurate AI Synthesis"])
        self.assertGreater(res.total_claims, 0)
        self.assertGreaterEqual(res.supported_count, 1)
        self.assertEqual(res.refuted_count, 0)
        self.assertLessEqual(res.trust_risk, 0.50)

    def test_verify_false_statement_document(self):
        text = "Қазақстан 1999 жылы тәуелсіздік алды."
        res = self.verifier.verify(text)
        self.assertGreater(res.total_claims, 0)
        self.assertGreaterEqual(res.refuted_count, 1)
        self.assertIn(res.quadrant_verdict, ["Human Misinformation", "Hallucinatory AI Disinformation"])
        self.assertGreaterEqual(res.factual_risk, 0.50)

    def test_verify_empty_document(self):
        res = self.verifier.verify("")
        self.assertEqual(res.total_claims, 0)
        self.assertEqual(res.quadrant_verdict, "Verified Human Fact")
        self.assertEqual(res.trust_risk, 0.0)

    def test_verifier_modes_and_neural_missing_checkpoint_fallback(self):
        text = "Қазақстан Республикасы 1991 жылы 16 желтоқсанда өз тәуелсіздігін ресми түрде жариялады."
        res_base = self.verifier.verify(text, verifier_mode="baseline")
        self.assertGreater(res_base.total_claims, 0)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            neural_fallback = TrustworthyDocumentVerifier(
                verifier_mode="neural",
                checkpoint_path="output/nonexistent_checkpoint_for_test.pt",
            )
            self.assertIsNone(neural_fallback.neural_model)
            self.assertTrue(len(caught) >= 1)
            res_fb = neural_fallback.verify(text)
            self.assertGreaterEqual(res_fb.supported_count, 1)

        with self.assertRaises(ValueError):
            TrustworthyDocumentVerifier(verifier_mode="invalid_mode")

    def test_morpho_mode_perfect_accuracy_on_kazakh_fever_benchmark(self):
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        bench_path = os.path.join(repo_root, "data", "kazakh_fever_benchmark.jsonl")
        with open(bench_path, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        metrics = FEVEREvaluator().evaluate_verifier(self.verifier, records)
        self.assertEqual(metrics["total_samples"], 36)
        self.assertAlmostEqual(metrics["nli_accuracy"], 1.0, places=4)
        self.assertAlmostEqual(metrics["nli_macro_f1"], 1.0, places=4)

    def test_dev_calibrated_hybrid_metrics_helper(self):
        import torch
        from scripts.evaluate_fever_checkpoint import compute_dev_calibrated_hybrid_metrics

        logits = torch.tensor(
            [
                [2.5, 0.1, 0.2],
                [0.2, 0.3, 0.2],
                [2.0, 1.5, 0.1],
            ],
            dtype=torch.float32,
        )
        pairs = [
            {"id": "1", "label": "SUPPORTED", "claim": "Астана — елорда.", "evidence": "Астана — елорда.", "evidence_sentences": ["Астана — елорда."]},
            {"id": "2", "label": "NOT_ENOUGH_INFO", "claim": "Бұл жоба туралы мәтінде дерек жоқ.", "evidence": "Астана — елорда.", "evidence_sentences": []},
            {"id": "3", "label": "REFUTES", "claim": "Қала 1991 жылы құрылды.", "evidence": "Қала 1999 жылы құрылды.", "evidence_sentences": ["Қала 1999 жылы құрылды."]},
        ]
        ret = [["Астана — елорда."], ["Астана — елорда."], ["Қала 1999 жылы құрылды."]]
        res = compute_dev_calibrated_hybrid_metrics(logits=logits, test_pairs=pairs, retrieved_evidence=ret)
        self.assertEqual(res["calibration_split"], "dev")
        self.assertEqual(res["meta_nei_adjusted_count"], 1)
        self.assertIn("accuracy", res)
        self.assertIn("macro_f1", res)


if __name__ == "__main__":
    unittest.main()
