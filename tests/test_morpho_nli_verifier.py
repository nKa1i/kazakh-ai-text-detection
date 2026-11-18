# -*- coding: utf-8 -*-
"""
Unit tests for Morphological NLI Cross-Encoder Architecture and Feature Extractor.
Tests models.morpho_nli_verifier components:
- MorphologicalAffixExtractor (16-dimensional feature vector)
- OfflineHeuristicNLIVerifier (calibrated rule-weighted verifier)
- MorphoNLIVerifier (cross-encoder architecture with defensive fallback)
"""

import unittest
from types import SimpleNamespace
from typing import List, Dict, Any

from models.morpho_nli_verifier import (
    HAS_TORCH,
    MorphologicalAffixExtractor,
    MorphoNLIVerifier,
    OfflineHeuristicNLIVerifier,
)

if HAS_TORCH:
    import torch
    import torch.nn as nn


class _TinyDummyEncoder(nn.Module if HAS_TORCH else object):
    """Lightweight deterministic encoder matching the HuggingFace AutoModel output contract."""

    def __init__(self, vocab_size: int = 128, hidden_size: int = 16):
        if HAS_TORCH:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=hidden_size)
            self.embeddings = nn.Module()
            self.embeddings.word_embeddings = nn.Embedding(vocab_size, hidden_size)
            self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, input_ids, attention_mask=None):
        emb = self.embeddings.word_embeddings(input_ids)
        if attention_mask is not None:
            emb = emb * attention_mask.unsqueeze(-1).to(emb.dtype)
        hidden = torch.tanh(self.proj(emb))
        return SimpleNamespace(last_hidden_state=hidden)


class _TinyDummyTokenizer:
    """Lightweight deterministic paired tokenizer producing PyTorch input tensors."""

    def __init__(self, vocab_size: int = 128):
        self.vocab_size = vocab_size

    def _encode_pair(self, claim: str, evidence: str) -> List[int]:
        ids = [1]
        for ch in (claim or "")[:40]:
            ids.append(3 + (ord(ch) % (self.vocab_size - 4)))
        ids.append(2)
        for ch in (evidence or "")[:60]:
            ids.append(3 + (ord(ch) % (self.vocab_size - 4)))
        ids.append(2)
        return ids

    def __call__(
        self,
        claims: Any,
        evidences: Any = None,
        max_length: int = 256,
        padding: Any = True,
        truncation: bool = True,
        return_tensors: str = "pt",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if isinstance(claims, str):
            claims_list = [claims]
            ev_list = [evidences if isinstance(evidences, str) else ""]
        else:
            claims_list = list(claims)
            ev_list = list(evidences) if evidences is not None else [""] * len(claims_list)

        encoded: List[List[int]] = []
        for c, e in zip(claims_list, ev_list):
            seq = self._encode_pair(c, e)
            if truncation and len(seq) > max_length:
                seq = seq[:max_length]
            encoded.append(seq)

        target_len = max_length if padding == "max_length" else max(len(x) for x in encoded)
        padded_ids = []
        attn_masks = []
        for seq in encoded:
            pad_n = max(0, target_len - len(seq))
            padded_ids.append(seq + [0] * pad_n)
            attn_masks.append([1] * len(seq) + [0] * pad_n)

        return {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
        }


class TestMorphologicalAffixExtractor(unittest.TestCase):
    def setUp(self):
        self.extractor = MorphologicalAffixExtractor()

    def test_feature_vector_dimension_and_types(self):
        claim = "Қазақстан 1991 жылы өз тәуелсіздігін жариялады."
        evidence = "1991 жылғы 16 желтоқсанда Қазақстан өз тәуелсіздігі туралы заң қабылдады."
        features = self.extractor.extract_features(claim, evidence)
        self.assertIsInstance(features, list)
        self.assertEqual(len(features), 16)
        for idx, val in enumerate(features):
            self.assertIsInstance(val, float, f"Feature index {idx} must be float, got {type(val)}")

    def test_extract_affix_features_negation_mismatch(self):
        claim = "Қазақстан 1991 жылы тәуелсіздік алған жоқ."
        evidence = "Қазақстан 1991 жылы 16 желтоқсанда өз тәуелсіздігін ресми түрде жариялады."
        features = self.extractor.extract_features(claim, evidence)
        self.assertEqual(len(features), 16)
        # Index 0: Claim negation
        self.assertEqual(features[0], 1.0)
        # Index 1: Evidence negation
        self.assertEqual(features[1], 0.0)
        # Index 2: Directional negation mismatch (XOR)
        self.assertEqual(features[2], 1.0)

    def test_negation_agreement_both_affirmative_or_both_negated(self):
        # Both affirmative
        claim_aff = "Астана — елорда."
        ev_aff = "Астана қаласы — бас қала."
        feat_aff = self.extractor.extract_features(claim_aff, ev_aff)
        self.assertEqual(feat_aff[0], 0.0)
        self.assertEqual(feat_aff[1], 0.0)
        self.assertEqual(feat_aff[2], 0.0)

        # Both negated
        claim_neg = "Бұл мәлімет шындыққа жанаспайды."
        ev_neg = "Келтірілген ақпарат шын емес."
        feat_neg = self.extractor.extract_features(claim_neg, ev_neg)
        self.assertEqual(feat_neg[0], 1.0)
        self.assertEqual(feat_neg[1], 1.0)
        self.assertEqual(feat_neg[2], 0.0)

    def test_extract_affix_features_temporal_conflict(self):
        claim = "Қазақстан 1998 жылы тәуелсіздік алды."
        evidence = "Қазақстан 1991 жылы өз тәуелсіздігін жариялады."
        features = self.extractor.extract_features(claim, evidence)
        # Index 3: Temporal calendar year conflict
        self.assertEqual(features[3], 1.0)

        # Same year -> no conflict
        claim_same = "Қазақстан 1991 жылы тәуелсіздік алды."
        feat_same = self.extractor.extract_features(claim_same, evidence)
        self.assertEqual(feat_same[3], 0.0)

    def test_numerical_quantity_mismatch(self):
        claim = "Жобаға 500 адам қатысты."
        evidence = "Жобаға 200 адам қатысып, жұмыс жасады."
        features = self.extractor.extract_features(claim, evidence)
        # Index 4: Numerical quantity mismatch (500 is in claim but not evidence)
        self.assertEqual(features[4], 1.0)

        # Matching numbers
        claim_match = "Жобаға 200 адам қатысты."
        feat_match = self.extractor.extract_features(claim_match, evidence)
        self.assertEqual(feat_match[4], 0.0)

    def test_evidential_markers(self):
        claim = "Ол жиналысқа барыпты."
        evidence = "Ол жиналысқа келді."
        features = self.extractor.extract_features(claim, evidence)
        # Index 5: Evidential marker in claim
        self.assertEqual(features[5], 1.0)
        # Index 6: Evidential marker in evidence
        self.assertEqual(features[6], 0.0)

        evidence_evid = "Ол жиналысқа келмеген көрінеді, басқа жаққа кетіпті."
        feat_evid = self.extractor.extract_features(claim, evidence_evid)
        self.assertEqual(feat_evid[6], 1.0)

    def test_modal_markers(self):
        claim_nec = "Жұмысты дер кезінде орындау керек."
        ev_nec = "Тапсырманы аяқтау тиіс."
        feat_nec = self.extractor.extract_features(claim_nec, ev_nec)
        # Index 7: Modal necessity marker
        self.assertEqual(feat_nec[7], 1.0)

        claim_poss = "Бұл нәтиже мүмкін емес, бірақ ықтимал шешім бар."
        feat_poss = self.extractor.extract_features(claim_poss, ev_nec)
        # Index 8: Modal possibility marker
        self.assertEqual(feat_poss[8], 1.0)

    def test_fst_and_surface_overlap_and_divergence(self):
        claim = "Астана — Қазақстанның елордасы."
        evidence = "Астана қаласы — Қазақстанның елордасы болып табылады."
        features = self.extractor.extract_features(claim, evidence)
        # Index 9: FST root overlap > 0.0
        self.assertGreater(features[9], 0.0)
        # Index 10: Surface overlap > 0.0
        self.assertGreater(features[10], 0.0)
        # Index 11: Lexical-FST divergence equals abs(surface - fst)
        self.assertAlmostEqual(features[11], abs(features[10] - features[9]), places=4)

    def test_subject_proper_noun_match(self):
        claim = "Астана қаласы 1997 жылы астана болды."
        evidence = "Астана — Қазақстан мемлекетінің елордасы."
        features = self.extractor.extract_features(claim, evidence)
        # Index 12: Subject proper noun match
        self.assertEqual(features[12], 1.0)

        evidence_mismatch = "Алматы қаласы — үлкен мегаполис."
        feat_mismatch = self.extractor.extract_features(claim, evidence_mismatch)
        self.assertEqual(feat_mismatch[12], 0.0)

    def test_case_agreement_alignment(self):
        claim = "Қазақстанның астанасы Астана."
        evidence = "Қазақстанның тарихы терең."
        features = self.extractor.extract_features(claim, evidence)
        # Index 13: Case agreement alignment score (Қазақстанның has genitive case in both)
        self.assertGreater(features[13], 0.0)

    def test_normalized_lengths(self):
        claim = "Бір екі үш төрт бес"
        evidence = "Бір екі үш төрт бес алты жеті сегіз тоғыз он"
        features = self.extractor.extract_features(claim, evidence)
        # Index 14: Normalized claim length min(1.0, 5 / 30.0)
        self.assertAlmostEqual(features[14], 5.0 / 30.0, places=4)
        # Index 15: Normalized evidence length min(1.0, 10 / 100.0)
        self.assertAlmostEqual(features[15], 10.0 / 100.0, places=4)

    def test_edge_cases_empty_or_whitespace_strings(self):
        features = self.extractor.extract_features("", "")
        self.assertEqual(len(features), 16)
        for val in features:
            self.assertEqual(val, 0.0)

        feat_ws = self.extractor.extract_features("   ", "\t\n")
        self.assertEqual(len(feat_ws), 16)
        for val in feat_ws:
            self.assertEqual(val, 0.0)

    def test_corrected_ablation_mode_indices(self):
        expected_modes = {
            "Ours (Full Morpho Cross-Encoder)": [],
            "- Negation Alignment": [0, 1, 2],
            "- Temporal / Calendar Conflicts": [3],
            "- Temporal / Calendar": [3],
            "- Evidentials & Epistemic Modals": [5, 6, 7, 8],
            "- Evidentials & Modality": [5, 6, 7, 8],
            "- FST Root Analysis": [9, 11, 12, 13],
            "Surface Token Overlap Only": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15],
        }
        for mode_name, expected in expected_modes.items():
            self.assertIn(mode_name, MorphologicalAffixExtractor.ABLATION_MODES)
            self.assertEqual(
                MorphologicalAffixExtractor.ABLATION_MODES[mode_name],
                expected,
                f"Mismatch in ABLATION_MODES for {mode_name}",
            )
            self.assertEqual(
                MorphologicalAffixExtractor.get_mask_indices_for_mode(mode_name),
                expected,
                f"Mismatch in get_mask_indices_for_mode for {mode_name}",
            )
            self.assertEqual(
                MorphologicalAffixExtractor.get_mask_indices_for_mode(mode_name.lower()),
                expected,
                f"Case-insensitive mismatch for {mode_name}",
            )
            self.assertEqual(
                MorphologicalAffixExtractor.get_mask_indices_for_mode(f"  {mode_name.upper()}  "),
                expected,
                f"Uppercase/whitespace mismatch for {mode_name}",
            )

        self.assertEqual(MorphologicalAffixExtractor.get_mask_indices_for_mode(None), [])
        self.assertEqual(MorphologicalAffixExtractor.get_mask_indices_for_mode(""), [])

        claim = (
            "Қазақстанның Астана қаласында 1998 жылы 500 адаммен елорда болмады, "
            "мүмкін оны көшіру керек деп ойлапты."
        )
        evidence = (
            "Қазақстанның Астана қаласының 1991 жылы 200 тұрғыны болыпты, "
            "мәртебесі сақталған."
        )
        full_feats = self.extractor.extract_features(claim, evidence)
        self.assertEqual(full_feats[0], 1.0)
        self.assertEqual(full_feats[1], 0.0)
        self.assertEqual(full_feats[2], 1.0)
        self.assertEqual(full_feats[3], 1.0)
        self.assertEqual(full_feats[4], 1.0)
        self.assertEqual(full_feats[5], 1.0)
        self.assertEqual(full_feats[6], 1.0)
        self.assertEqual(full_feats[7], 1.0)
        self.assertEqual(full_feats[8], 1.0)
        self.assertGreater(full_feats[9], 0.0)
        self.assertGreater(full_feats[10], 0.0)
        self.assertGreater(full_feats[12], 0.0)
        self.assertGreater(full_feats[13], 0.0)

        # - Negation Alignment must zero neg_c (0), neg_e (1), and neg_mismatch (2) simultaneously
        neg_masked = self.extractor.extract_features(
            claim, evidence, ablation_mode="- Negation Alignment"
        )
        self.assertEqual(neg_masked[0], 0.0)
        self.assertEqual(neg_masked[1], 0.0)
        self.assertEqual(neg_masked[2], 0.0)
        self.assertEqual(neg_masked[3], 1.0)

        neg_ev_masked = self.extractor.extract_features(
            "Астана елорда болып табылады.",
            "Астана елорда емес.",
            ablation_mode="- Negation Alignment",
        )
        self.assertEqual(neg_ev_masked[0], 0.0)
        self.assertEqual(neg_ev_masked[1], 0.0)
        self.assertEqual(neg_ev_masked[2], 0.0)

        # - Temporal / Calendar Conflicts masks only dim 3
        temp_masked = self.extractor.extract_features(
            claim, evidence, ablation_mode="- Temporal / Calendar Conflicts"
        )
        self.assertEqual(temp_masked[3], 0.0)
        self.assertEqual(temp_masked[4], 1.0)

        # - Evidentials & Epistemic Modals masks [5, 6, 7, 8] and keeps dim 4 (num_mismatch) unmasked
        evid_masked = self.extractor.extract_features(
            claim, evidence, ablation_mode="- Evidentials & Epistemic Modals"
        )
        for idx in (5, 6, 7, 8):
            self.assertEqual(evid_masked[idx], 0.0)
        self.assertEqual(evid_masked[4], 1.0)

        # - FST Root Analysis masks [9, 11, 12, 13] and keeps dim 8 (modal_poss) & dim 10 (surf_overlap) unmasked
        fst_masked = self.extractor.extract_features(
            claim, evidence, ablation_mode="- FST Root Analysis"
        )
        for idx in (9, 11, 12, 13):
            self.assertEqual(fst_masked[idx], 0.0)
        self.assertEqual(fst_masked[8], 1.0)
        self.assertGreater(fst_masked[10], 0.0)

        # Surface Token Overlap Only masks all dimensions except dim 10 (surf_overlap), including dim 9
        surf_only = self.extractor.extract_features(
            claim, evidence, ablation_mode="Surface Token Overlap Only"
        )
        for idx in range(16):
            if idx == 10:
                self.assertGreater(surf_only[idx], 0.0)
            else:
                self.assertEqual(surf_only[idx], 0.0, f"Expected dim {idx} to be masked in Surface Only")


class TestOfflineHeuristicNLIVerifier(unittest.TestCase):
    def setUp(self):
        self.verifier = OfflineHeuristicNLIVerifier()

    def test_prediction_supported(self):
        pred = self.verifier.predict_pair(
            claim="Астана — Қазақстанның елордасы.",
            evidence="Астана қаласы — Қазақстанның елордасы болып табылады."
        )
        self.assertIsInstance(pred, dict)
        self.assertEqual(pred["label"], "SUPPORTED")
        self.assertGreater(pred["confidence"], 0.5)
        self.assertIn("probabilities", pred)
        self.assertIn("features", pred)
        self.assertEqual(len(pred["features"]), 16)

    def test_prediction_refutes_temporal_conflict(self):
        pred_ref = self.verifier.predict_pair(
            claim="Қазақстан өз тәуелсіздігін 1998 жылы жариялаған.",
            evidence="Қазақстан 1991 жылы 16 желтоқсанда өз тәуелсіздігін ресми түрде жариялады."
        )
        self.assertEqual(pred_ref["label"], "REFUTES")
        self.assertGreater(pred_ref["confidence"], 0.5)
        self.assertGreater(pred_ref["probabilities"]["REFUTES"], pred_ref["probabilities"]["SUPPORTED"])

    def test_prediction_refutes_negation_mismatch(self):
        pred_neg = self.verifier.predict_pair(
            claim="Қазақстан 1991 жылы тәуелсіздік алған жоқ.",
            evidence="Қазақстан 1991 жылы 16 желтоқсанда өз тәуелсіздігін ресми түрде жариялады."
        )
        self.assertEqual(pred_neg["label"], "REFUTES")
        self.assertGreater(pred_neg["confidence"], 0.5)

    def test_prediction_not_enough_info_unrelated(self):
        pred_nei = self.verifier.predict_pair(
            claim="Марс планетасында өмір бар.",
            evidence="Астана қаласы — Қазақстанның елордасы болып табылады."
        )
        self.assertEqual(pred_nei["label"], "NOT_ENOUGH_INFO")

    def test_predict_batch(self):
        pairs = [
            ("Астана — Қазақстанның елордасы.", "Астана қаласы — Қазақстанның елордасы болып табылады."),
            ("Қазақстан өз тәуелсіздігін 1998 жылы жариялаған.", "Қазақстан 1991 жылы 16 желтоқсанда өз тәуелсіздігін ресми түрде жариялады."),
            ("Марс планетасында өмір бар.", "Астана қаласы — Қазақстанның елордасы болып табылады."),
        ]
        results = self.verifier.predict_batch(pairs)
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0]["label"], "SUPPORTED")
        self.assertEqual(results[1]["label"], "REFUTES")
        self.assertEqual(results[2]["label"], "NOT_ENOUGH_INFO")

    def test_empty_input_edge_case(self):
        pred = self.verifier.predict_pair("", "")
        self.assertEqual(pred["label"], "NOT_ENOUGH_INFO")


class TestMorphoNLIVerifier(unittest.TestCase):
    def test_instantiation_and_prediction(self):
        model = MorphoNLIVerifier(hidden_dim=768, morpho_dim=16, num_classes=3)
        self.assertEqual(model.num_classes, 3)
        self.assertEqual(model.morpho_dim, 16)

        pred = model.predict_pair(
            claim="Астана — Қазақстанның елордасы.",
            evidence="Астана қаласы — Қазақстанның елордасы болып табылады."
        )
        self.assertIsInstance(pred, dict)
        self.assertIn("label", pred)
        self.assertIn(pred["label"], ["SUPPORTED", "REFUTES", "NOT_ENOUGH_INFO"])
        self.assertIn("probabilities", pred)
        self.assertIn("features", pred)

    @unittest.skipUnless(HAS_TORCH, "PyTorch is required for gated_mlp fusion tests")
    def test_gated_mlp_fusion_forward_and_cached_cls_parity(self):
        with self.assertRaises(ValueError):
            MorphoNLIVerifier(hidden_dim=16, fusion_mode="unknown_fusion")

        torch.manual_seed(42)
        dummy_encoder = _TinyDummyEncoder(vocab_size=128, hidden_size=16)
        dummy_tok = _TinyDummyTokenizer(vocab_size=128)
        model = MorphoNLIVerifier(
            hidden_dim=768,  # overridden by encoder.config.hidden_size when encoder is provided
            morpho_dim=16,
            num_classes=3,
            dropout_prob=0.0,
            backbone_name_or_path=None,
            fusion_mode="gated_mlp",
            text_proj_dim=32,
            morpho_proj_dim=24,
            tokenizer=dummy_tok,
            encoder=dummy_encoder,
        )
        self.assertEqual(model.fusion_mode, "gated_mlp")
        self.assertEqual(model.hidden_dim, 16)
        self.assertEqual(model.text_proj_dim, 32)
        self.assertEqual(model.morpho_proj_dim, 24)
        self.assertEqual(model.classifier.in_features, 32 + 24)
        self.assertEqual(model.classifier.out_features, 3)

        model.eval()
        enc = dummy_tok(
            ["Астана — елорда.", "Қазақстан 1998 жылы болды."],
            ["Астана қаласы — елорда.", "Қазақстан 1991 жылы болды."],
            padding=True,
        )
        morpho = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.75, 0.65, 0.10, 1.0, 0.50, 0.10, 0.04],
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.80, 0.80, 0.00, 1.0, 0.40, 0.13, 0.04],
            ],
            dtype=torch.float32,
        )

        with torch.no_grad():
            h_cls = model.encoder(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
            ).last_hidden_state[:, 0, :]
            logits_full = model.forward(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                morpho_features=morpho,
            )
            logits_hcls = model.forward(h_cls=h_cls, morpho_features=morpho)
            logits_cached = model.classify_from_cached_cls(h_cls, morpho)

        self.assertEqual(tuple(logits_full.shape), (2, 3))
        self.assertEqual(tuple(logits_hcls.shape), (2, 3))
        self.assertEqual(tuple(logits_cached.shape), (2, 3))
        self.assertLess(torch.max(torch.abs(logits_full - logits_hcls)).item(), 1e-6)
        self.assertLess(torch.max(torch.abs(logits_full - logits_cached)).item(), 1e-6)
        self.assertLess(torch.max(torch.abs(logits_hcls - logits_cached)).item(), 1e-6)

        # Masking dim 9 (fst_overlap) must alter logits cleanly while preserving shape
        morpho_masked = morpho.clone()
        morpho_masked[:, 9] = 0.0
        with torch.no_grad():
            logits_masked = model.forward(h_cls=h_cls, morpho_features=morpho_masked)
        self.assertEqual(tuple(logits_masked.shape), (2, 3))
        self.assertTrue(torch.isfinite(logits_masked).all().item())
        self.assertGreater(torch.max(torch.abs(logits_full - logits_masked)).item(), 1e-6)

        # Verify clean gradient flow across encoder and gated_mlp head
        model.train()
        model.zero_grad()
        loss = model.forward(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            morpho_features=morpho,
        ).sum()
        loss.backward()
        for param_name in (
            "encoder.proj.weight",
            "text_norm.weight",
            "text_proj.weight",
            "text_post_norm.weight",
            "morpho_fc1.weight",
            "morpho_norm1.weight",
            "morpho_fc2.weight",
            "morpho_norm2.weight",
            "gate_proj.weight",
            "classifier.weight",
        ):
            param = dict(model.named_parameters())[param_name]
            self.assertIsNotNone(param.grad, f"Missing gradient for {param_name}")
            self.assertEqual(tuple(param.grad.shape), tuple(param.shape))
            self.assertTrue(torch.isfinite(param.grad).all().item())

        arch = model.export_arch_config()
        self.assertEqual(arch["model_class"], "MorphoNLIVerifier")
        self.assertIsNone(arch["backbone_name"])
        self.assertEqual(arch["fusion_mode"], "gated_mlp")
        self.assertEqual(arch["hidden_dim"], 16)
        self.assertEqual(arch["morpho_dim"], 16)
        self.assertEqual(arch["num_classes"], 3)
        self.assertEqual(arch["text_proj_dim"], 32)
        self.assertEqual(arch["morpho_proj_dim"], 24)

    @unittest.skipUnless(HAS_TORCH, "PyTorch is required for neural predict_pair tests")
    def test_predict_pair_neural_vs_heuristic_fallback(self):
        claim = "Астана — Қазақстанның елордасы."
        evidence = "Астана қаласы — Қазақстанның елордасы болып табылады."

        # Untrained model without loaded weights falls back to heuristic
        untrained = MorphoNLIVerifier(hidden_dim=16, morpho_dim=16, num_classes=3)
        self.assertFalse(untrained._weights_loaded)
        pred_heur = untrained.predict_pair(claim, evidence)
        self.assertEqual(pred_heur["inference_mode"], "heuristic")
        self.assertEqual(pred_heur["label"], "SUPPORTED")

        # Even with _weights_loaded=True, missing encoder/tokenizer falls back cleanly
        untrained._weights_loaded = True
        pred_missing_enc = untrained.predict_pair(claim, evidence)
        self.assertEqual(pred_missing_enc["inference_mode"], "heuristic")

        # Neural inference when _weights_loaded=True + encoder + tokenizer
        torch.manual_seed(7)
        dummy_encoder = _TinyDummyEncoder(vocab_size=128, hidden_size=16)
        dummy_tok = _TinyDummyTokenizer(vocab_size=128)
        neural_model = MorphoNLIVerifier(
            hidden_dim=16,
            morpho_dim=16,
            num_classes=3,
            dropout_prob=0.0,
            fusion_mode="gated_mlp",
            text_proj_dim=32,
            morpho_proj_dim=24,
            tokenizer=dummy_tok,
            encoder=dummy_encoder,
        )
        # Amplify morpho weights so masking FST features produces a clear probability shift
        with torch.no_grad():
            neural_model.morpho_fc1.weight.mul_(4.0)
            neural_model.gate_proj.bias.fill_(2.0)
            neural_model.classifier.weight.mul_(2.0)

        # Before _weights_loaded=True, still uses heuristic
        self.assertEqual(neural_model.predict_pair(claim, evidence)["inference_mode"], "heuristic")

        neural_model._weights_loaded = True
        neural_model.eval()
        pred_neural = neural_model.predict_pair(claim, evidence)
        self.assertEqual(pred_neural["inference_mode"], "neural")
        self.assertIn(pred_neural["label"], ["SUPPORTED", "REFUTES", "NOT_ENOUGH_INFO"])
        self.assertEqual(len(pred_neural["features"]), 16)

        with torch.no_grad():
            enc = dummy_tok(claim, evidence, max_length=neural_model.max_length, padding=True, truncation=True, return_tensors="pt")
            m_tensor = torch.tensor([pred_neural["features"]], dtype=torch.float32)
            logits = neural_model.forward(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                morpho_features=m_tensor,
            )
            expected_probs = torch.softmax(logits, dim=-1)[0]

        id_to_label = {0: "SUPPORTED", 1: "REFUTES", 2: "NOT_ENOUGH_INFO"}
        for idx, lbl in id_to_label.items():
            self.assertAlmostEqual(pred_neural["probabilities"][lbl], float(expected_probs[idx].item()), places=6)
        expected_label = id_to_label[int(torch.argmax(expected_probs).item())]
        self.assertEqual(pred_neural["label"], expected_label)
        self.assertAlmostEqual(pred_neural["confidence"], float(expected_probs.max().item()), places=6)

        # Respects ablation_mode and mask_indices
        pred_ablation = neural_model.predict_pair(claim, evidence, ablation_mode="- FST Root Analysis")
        self.assertEqual(pred_ablation["inference_mode"], "neural")
        for idx in (9, 11, 12, 13):
            self.assertEqual(pred_ablation["features"][idx], 0.0)
        self.assertGreater(pred_ablation["features"][10], 0.0)
        prob_diff = max(
            abs(pred_ablation["probabilities"][lbl] - pred_neural["probabilities"][lbl])
            for lbl in id_to_label.values()
        )
        self.assertGreater(prob_diff, 1e-6)

        pred_explicit_mask = neural_model.predict_pair(claim, evidence, mask_indices=[9, 10])
        self.assertEqual(pred_explicit_mask["features"][9], 0.0)
        self.assertEqual(pred_explicit_mask["features"][10], 0.0)

        batch_preds = neural_model.predict_batch([(claim, evidence), ("", "")])
        self.assertEqual(len(batch_preds), 2)
        self.assertTrue(all(item["inference_mode"] == "neural" for item in batch_preds))
        self.assertAlmostEqual(
            batch_preds[0]["probabilities"][pred_neural["label"]],
            pred_neural["probabilities"][pred_neural["label"]],
            places=6,
        )


class Improvement5MorphoEdgeCaseTests(unittest.TestCase):
    """Verifies Improvement 5 morphological negation guards, numeric/antonym conflicts, and directional coverage."""

    def setUp(self):
        self.extractor = MorphologicalAffixExtractor()
        self.verifier = OfflineHeuristicNLIVerifier(extractor=self.extractor)

    def test_negation_false_positive_guards(self):
        false_positive_texts = [
            "Заң мүліктік және мүліктік емес қатынастарды реттейді.",
            "Соңғы жылдары өндіріс көлемі едәуір көбейді.",
            "Ол алма немесе алмұрт сатып алды.",
            "Албайт атауы тарихи деректерде кездеседі.",
            "Аймақтың климаты шұғыл континенттік болып келеді.",
        ]
        for txt in false_positive_texts:
            self.assertFalse(
                self.extractor._has_negation(txt),
                f"Expected _has_negation=False for non-negative text: {txt}",
            )

    def test_entity_substitution_refuted(self):
        claim = "Шымкент — Қазақстан Республикасының елордасы."
        evidence = "Астана — Қазақстан Республикасының елордасы."
        res = self.verifier.predict_pair(claim, evidence)
        self.assertEqual(res["label"], "REFUTES")

    def test_roman_century_conflict_refuted(self):
        claim = "Қазақ хандығы XVIII ғасырда құрылды."
        evidence = "Қазақ хандығы XIX ғасырда құрылған мемлекеттік құрылым емес."
        res_pair = self.verifier.predict_pair(
            "Бұл қала XVIII ғасырда салынған.",
            "Тарихи деректер бойынша бұл қала XIX ғасырда салынған.",
        )
        self.assertTrue(
            self.extractor.has_strict_numeric_conflict(
                "Бұл қала XVIII ғасырда салынған.",
                "Бұл қала XIX ғасырда салынған.",
            )
        )
        self.assertEqual(res_pair["label"], "REFUTES")
        self.assertIsNotNone(claim)
        self.assertIsNotNone(evidence)

    def test_antonym_and_lexical_conflicts_refuted(self):
        script_pair = self.verifier.predict_pair(
            "Ыбырай Алтынсарин оқулықты латын графикасымен жазды.",
            "Ыбырай Алтынсарин оқулықты кирилл графикасымен жазды.",
        )
        self.assertEqual(script_pair["label"], "REFUTES")

        water_pair = self.verifier.predict_pair(
            "Балқаш көлінің батыс бөлігі толығымен ащы сулы болып келеді.",
            "Балқаш көлінің батыс бөлігі тұщы сулы болып келеді.",
        )
        self.assertEqual(water_pair["label"], "REFUTES")

        nat_pair = self.verifier.predict_pair(
            "Болашақ стипендиясы қырғызстандық жастарға беріледі.",
            "Болашақ стипендиясы қазақстандық жастарға беріледі.",
        )
        self.assertEqual(nat_pair["label"], "REFUTES")

    def test_directional_claim_stem_coverage_supported(self):
        claim = "Қазақстан 1991 жылы тәуелсіздік алды."
        evidence = (
            "1991 жылы 16 желтоқсанда Қазақстан Республикасы мемлекеттік "
            "тәуелсіздік алды және егемен ел атанды болды."
        )
        res = self.verifier.predict_pair(claim, evidence)
        self.assertLessEqual(res["features"][9], 0.35)
        self.assertGreaterEqual(res["features"][9], 0.25)
        self.assertGreaterEqual(self.extractor.compute_claim_stem_coverage(claim, evidence), 0.72)
        self.assertEqual(res["label"], "SUPPORTED")


if __name__ == "__main__":
    unittest.main()
