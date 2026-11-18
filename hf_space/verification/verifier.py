# -*- coding: utf-8 -*-
"""
verification/verifier.py: Unified High-Level Facade for Trustworthy Document Verification.
Coordinates Document AI Detection, Atomic Claim Extraction, Evidence Retrieval,
Dual-Mode NLI Consistency Verification (Morphological vs Baseline), and 2D Continuous Trust Matrix Scoring.
"""

import os
import re
import json
import math
import warnings
from typing import Optional, Any, List, Dict, Tuple, Mapping

from verification.evidence import DocumentTrustResult, ClaimVerificationResult, EvidencePassage
from verification.knowledge_store import KnowledgeStore
from verification.retriever import HybridEvidenceRetriever
from verification.claim_extractor import KazakhClaimExtractor
from verification.nli_verifier import NLIClaimVerifier
from verification.trust_scorer import DualRiskTrustScorer
from models.morpho_nli_verifier import MorphologicalAffixExtractor, OfflineHeuristicNLIVerifier


class TrustworthyDocumentVerifier:
    """
    High-level facade orchestrating stylistic AI text detection with
    encyclopedic evidence retrieval and factual verification.
    Supports verification modes ('morpho', 'baseline', 'neural') and continuous
    2D Trust Matrix Cartesian coordinates.
    """

    VALID_MODES = ("morpho", "baseline", "neural")
    DEFAULT_BACKBONE_NAME = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
    IGNORABLE_BUFFER_KEYS = frozenset({"encoder.embeddings.position_ids", "embeddings.position_ids"})

    def __init__(
        self,
        ai_detector: Optional[Any] = None,
        knowledge_store: Optional[KnowledgeStore] = None,
        corpus_path: Optional[str] = None,
        alpha: float = 0.50,
        verifier_mode: str = "morpho",
        checkpoint_path: Optional[str] = None,
    ):
        self.ai_detector = ai_detector
        mode_norm = (verifier_mode or "morpho").lower().strip()
        if mode_norm not in self.VALID_MODES:
            raise ValueError(
                f"Unknown verifier_mode '{verifier_mode}'. Choose 'morpho', 'baseline', or 'neural'."
            )
        self.verifier_mode = mode_norm
        self.checkpoint_path = checkpoint_path

        # Initialize knowledge store
        if knowledge_store is not None:
            self.store = knowledge_store
        else:
            default_corpus = corpus_path or os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "data",
                "kazakh_knowledge_corpus.jsonl"
            )
            if os.path.exists(default_corpus):
                self.store = KnowledgeStore.from_jsonl(default_corpus)
            else:
                self.store = KnowledgeStore()

        self.retriever = HybridEvidenceRetriever(self.store)
        self.extractor = KazakhClaimExtractor()
        self.nli = NLIClaimVerifier()
        self.morpho_extractor = MorphologicalAffixExtractor()
        self.morpho_nli = OfflineHeuristicNLIVerifier(extractor=self.morpho_extractor)
        self.scorer = DualRiskTrustScorer(alpha=alpha)

        self.neural_model: Optional[Any] = None
        self.neural_tokenizer: Optional[Any] = None
        self.neural_max_length: int = 256
        self.neural_class_bias: Tuple[float, float, float] = (0.0, -0.2, 0.2)
        self._neural_init_attempted: bool = False
        if self.verifier_mode == "neural":
            self._init_neural_verifier(checkpoint_path)

    def _init_neural_verifier(self, checkpoint_path: Optional[str] = None) -> None:
        """
        Loads optional neural MorphoNLIVerifier checkpoint on CPU with dev-calibrated priors.
        Falls back cleanly to offline 'morpho' mode if PyTorch/Transformers or checkpoint is missing.
        """
        self._neural_init_attempted = True
        try:
            import torch
            from transformers import AutoConfig, AutoModel, AutoTokenizer
            from models.morpho_nli_verifier import MorphoNLIVerifier
        except Exception as exc:
            warnings.warn(
                f"Neural verifier dependencies unavailable ({exc}); falling back to 'morpho' mode.",
                RuntimeWarning,
            )
            return

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if checkpoint_path:
            ckpt_cand = checkpoint_path
            if not os.path.isfile(ckpt_cand):
                ckpt_cand = os.path.join(repo_root, checkpoint_path)
        else:
            ckpt_cand = os.path.join(repo_root, "output", "best_ours_morpho_verifier.pt")

        if not os.path.isfile(ckpt_cand):
            warnings.warn(
                f"Neural checkpoint not found at '{ckpt_cand}'; falling back to 'morpho' mode.",
                RuntimeWarning,
            )
            return

        try:
            sidecar: Dict[str, Any] = {}
            stem, _ = os.path.splitext(ckpt_cand)
            for meta_path in (f"{ckpt_cand}.meta.json", f"{stem}.meta.json"):
                if os.path.isfile(meta_path):
                    with open(meta_path, "r", encoding="utf-8") as f:
                        parsed = json.load(f)
                    if isinstance(parsed, dict):
                        sidecar = parsed
                        break

            try:
                raw_sd = torch.load(ckpt_cand, map_location="cpu", weights_only=True)
            except TypeError:
                raw_sd = torch.load(ckpt_cand, map_location="cpu")

            if not isinstance(raw_sd, Mapping) or not raw_sd:
                raise ValueError(f"Empty or invalid state_dict in '{ckpt_cand}'")

            fusion_mode = "gated_mlp" if "gate_proj.weight" in raw_sd else "linear"
            if fusion_mode == "gated_mlp" and "morpho_fc1.weight" in raw_sd:
                morpho_dim = int(raw_sd["morpho_fc1.weight"].shape[1])
            else:
                morpho_dim = int(sidecar.get("morpho_dim", 16))
            num_classes = (
                int(raw_sd["classifier.weight"].shape[0])
                if "classifier.weight" in raw_sd
                else int(sidecar.get("num_classes", 3))
            )
            if fusion_mode == "gated_mlp" and "text_proj.weight" in raw_sd:
                hidden_dim = int(raw_sd["text_proj.weight"].shape[1])
            elif fusion_mode == "linear" and "classifier.weight" in raw_sd:
                hidden_dim = int(raw_sd["classifier.weight"].shape[1]) - morpho_dim
            else:
                hidden_dim = int(sidecar.get("hidden_dim", 768))
            text_proj_dim = (
                int(raw_sd["text_proj.weight"].shape[0])
                if "text_proj.weight" in raw_sd
                else int(sidecar.get("text_proj_dim", 128))
            )
            morpho_proj_dim = (
                int(raw_sd["morpho_fc1.weight"].shape[0])
                if "morpho_fc1.weight" in raw_sd
                else int(sidecar.get("morpho_proj_dim", 64))
            )
            self.neural_max_length = int(sidecar.get("max_length", 256))

            config_source = sidecar.get("backbone_name") or self.DEFAULT_BACKBONE_NAME
            local_dir = sidecar.get("local_config_dir")
            for cand_dir in (
                local_dir,
                os.path.join(repo_root, str(local_dir)) if local_dir else None,
                os.path.join(repo_root, "output", "ours_backbone_config"),
            ):
                if cand_dir and os.path.isdir(cand_dir):
                    config_source = cand_dir
                    break

            try:
                cfg = AutoConfig.from_pretrained(config_source, local_files_only=True)
                tokenizer = AutoTokenizer.from_pretrained(config_source, local_files_only=True)
            except Exception:
                cfg = AutoConfig.from_pretrained(config_source)
                tokenizer = AutoTokenizer.from_pretrained(config_source)

            encoder = AutoModel.from_config(cfg)
            enc_hidden_dim = int(getattr(getattr(encoder, "config", None), "hidden_size", hidden_dim))
            model = MorphoNLIVerifier(
                hidden_dim=enc_hidden_dim,
                morpho_dim=morpho_dim,
                num_classes=num_classes,
                dropout_prob=0.0,
                backbone_name_or_path=None,
                fusion_mode=fusion_mode,
                text_proj_dim=text_proj_dim,
                morpho_proj_dim=morpho_proj_dim,
                max_length=self.neural_max_length,
                encoder=encoder,
            )
            if hasattr(model, "float"):
                model = model.float()

            model_keys = set(model.state_dict().keys())
            ckpt_keys = set(raw_sd.keys())
            missing_non_buf = sorted((model_keys - ckpt_keys) - self.IGNORABLE_BUFFER_KEYS)
            unexpected_non_buf = sorted((ckpt_keys - model_keys) - self.IGNORABLE_BUFFER_KEYS)
            if missing_non_buf or unexpected_non_buf:
                raise RuntimeError(
                    f"Checkpoint key mismatch: missing={missing_non_buf}, unexpected={unexpected_non_buf}"
                )
            sanitized_sd = {
                k: v for k, v in raw_sd.items()
                if k in model_keys or k not in self.IGNORABLE_BUFFER_KEYS
            }
            model.load_state_dict(sanitized_sd, strict=False)
            model._weights_loaded = True
            model.eval()

            self.neural_model = model
            self.neural_tokenizer = tokenizer
        except Exception as exc:
            self.neural_model = None
            self.neural_tokenizer = None
            warnings.warn(
                f"Failed to load neural checkpoint '{ckpt_cand}' ({exc}); falling back to 'morpho' mode.",
                RuntimeWarning,
            )

    def _predict_neural_pair(self, claim: str, evidence: str) -> Dict[str, Any]:
        """Runs calibrated hybrid neural + morphological NLI inference with clean morpho fallback."""
        if self.neural_model is None or self.neural_tokenizer is None:
            return self.morpho_nli.predict_pair(claim, evidence)

        if self.morpho_extractor.has_meta_nei_marker(claim):
            return self.morpho_nli.predict_pair(claim, evidence)

        try:
            import torch

            raw_feats = self.morpho_extractor.extract_features(claim, evidence)
            enc = self.neural_tokenizer(
                claim,
                evidence,
                max_length=self.neural_max_length,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            morpho_tensor = torch.tensor([raw_feats], dtype=torch.float32)
            with torch.no_grad():
                logits = self.neural_model(
                    input_ids=enc["input_ids"],
                    attention_mask=enc.get("attention_mask"),
                    morpho_features=morpho_tensor,
                )[0].detach().cpu().clone()

            for idx, bias in enumerate(self.neural_class_bias):
                if idx < logits.shape[0]:
                    logits[idx] = logits[idx] + float(bias)

            morpho_res = self.morpho_nli.predict_pair(claim, evidence)
            if morpho_res.get("label") in ("REFUTES", "REFUTED") and (
                raw_feats[3] > 0.0 or raw_feats[4] > 0.0
            ):
                logits[1] = logits[1] + 0.35

            probs = torch.softmax(logits, dim=-1).tolist()
            id_to_lbl = {0: "SUPPORTED", 1: "REFUTES", 2: "NOT_ENOUGH_INFO"}
            pred_id = int(torch.argmax(logits).item())
            pred_lbl = id_to_lbl.get(pred_id, "NOT_ENOUGH_INFO")
            return {
                "label": pred_lbl,
                "confidence": float(probs[pred_id]),
                "probabilities": {id_to_lbl[i]: float(probs[i]) for i in range(3)},
                "features": raw_feats,
                "explanation": (
                    f"Neural MorphoNLIVerifier ({pred_lbl}, p={probs[pred_id]:.3f}, "
                    f"fst_jaccard={raw_feats[9]:.2f}, morpho_signal={morpho_res.get('label')})"
                ),
                "inference_mode": "neural",
            }
        except Exception:
            return self.morpho_nli.predict_pair(claim, evidence)

    def _get_ai_risk(self, text: str) -> float:
        """Runs the underlying AI detector or fallback heuristic to compute AI probability."""
        if self.ai_detector is not None:
            try:
                if hasattr(self.ai_detector, "predict_document"):
                    res = self.ai_detector.predict_document(text)
                    return getattr(res, "document_ai_probability", 0.0)
                elif hasattr(self.ai_detector, "predict"):
                    res = self.ai_detector.predict(text)
                    if isinstance(res, dict):
                        return float(res.get("ai_probability", 0.0))
            except Exception:
                pass

        # Fallback to local heuristic detector if present
        try:
            from models.heuristic_detector import OfflineHeuristicDetector
            hd = OfflineHeuristicDetector()
            res = hd.predict(text)
            return float(res.get("ai_probability", 0.0))
        except Exception:
            return 0.0

    def _select_best_evidence_and_predict(
        self,
        claim_text: str,
        evidence: List[EvidencePassage],
        mode: str = "morpho",
    ) -> Tuple[str, Dict[str, Any], List[float]]:
        """
        Selects the most informative evidence passage/sentence and computes
        morphological feature alignment and NLI prediction.
        Weights FST root overlap alongside BM25 passage rank and sentence granularity.
        """
        predict_fn = self._predict_neural_pair if mode == "neural" else self.morpho_nli.predict_pair

        if not evidence:
            raw_feats = self.morpho_extractor.extract_features(claim_text, "")
            pred = predict_fn(claim_text, "")
            return "", pred, raw_feats

        candidates_with_meta: List[Tuple[str, int, bool]] = []
        seen: set = set()
        for p_rank, p in enumerate(evidence):
            p_text = (p.text or "").strip()
            if not p_text:
                continue
            sentences = re.split(r'(?<=[.!?])\s+', p_text)
            for s in sentences:
                s_clean = s.strip()
                if s_clean and len(s_clean) >= 10 and s_clean not in seen:
                    seen.add(s_clean)
                    candidates_with_meta.append((s_clean, p_rank, False))
            if p_text not in seen:
                seen.add(p_text)
                candidates_with_meta.append((p_text, p_rank, True))

        if not candidates_with_meta:
            first_text = (evidence[0].text or "").strip() if evidence else ""
            candidates_with_meta = [(first_text, 0, True)]

        best_cand = candidates_with_meta[0][0]
        best_pred = predict_fn(claim_text, best_cand)
        best_feats = best_pred.get("features") or self.morpho_extractor.extract_features(claim_text, best_cand)
        best_score = -1.0

        for cand, p_rank, is_full_passage in candidates_with_meta:
            p_res = predict_fn(claim_text, cand)
            raw_lbl = str(p_res.get("label", "")).upper()
            conf = float(p_res.get("confidence", 0.0))
            feats = p_res.get("features") or self.morpho_extractor.extract_features(claim_text, cand)
            stem_overlap = float(feats[9]) if len(feats) > 9 else 0.0

            rank_bonus = max(0.0, (2 - p_rank) * 1.5)
            sent_bonus = 1.0 if not is_full_passage else 0.0

            if raw_lbl in ("REFUTES", "REFUTED"):
                score = 22.0 + conf * 10.0 + stem_overlap * 20.0 + rank_bonus + sent_bonus
            elif raw_lbl in ("SUPPORTED", "SUPPORTS"):
                score = 20.0 + conf * 10.0 + stem_overlap * 20.0 + rank_bonus + sent_bonus
            else:
                score = 10.0 + stem_overlap * 10.0 + conf

            if score > best_score:
                best_score = score
                best_cand = cand
                best_pred = p_res
                best_feats = feats

        return best_cand, best_pred, best_feats

    def _build_morpho_dict(self, raw_feats: List[float]) -> Dict[str, Any]:
        """Converts raw 16-dimensional float vector into labeled diagnostic dictionary."""
        feats = list(raw_feats) + [0.0] * max(0, 16 - len(raw_feats))
        morpho_dict = {
            "claim_negation": float(feats[0]),
            "evidence_negation": float(feats[1]),
            "directional_negation_mismatch": float(feats[2]),
            "calendar_year_conflict": float(feats[3]),
            "number_mismatch": float(feats[4]),
            "has_claim_evidential": bool(feats[5]),
            "has_evidence_evidential": bool(feats[6]),
            "has_modal_necessity": bool(feats[7]),
            "has_modal_possibility": bool(feats[8]),
            "fst_root_jaccard": float(feats[9]),
            "surface_token_overlap": float(feats[10]),
            "lexical_fst_divergence": float(feats[11]),
            "subject_proper_noun_match": float(feats[12]),
            "case_suffix_alignment": float(feats[13]),
            "claim_length_norm": float(feats[14]),
            "evidence_length_norm": float(feats[15]),
            "fst_jaccard": float(feats[9]),
        }
        return morpho_dict

    def verify(self, text: str, verifier_mode: Optional[str] = None) -> DocumentTrustResult:
        """
        Executes end-to-end factual and stylistic verification on a Kazakh document.
        Supports dual modes ('morpho' vs 'baseline') and returns full 2D continuous trust coordinates.
        """
        t_clean = (text or "").strip()
        if not t_clean:
            return DocumentTrustResult(
                doc_text=text,
                ai_risk=0.0,
                factual_risk=0.0,
                trust_risk=0.0,
                quadrant_verdict="Verified Human Fact",
                claims=[],
                total_claims=0,
                supported_count=0,
                refuted_count=0,
                nei_count=0,
                t_fact=0.0,
                t_gen=1.0,
                composite_trust=round(math.sqrt(0.5), 4),
                quadrant_code="Q1"
            )

        mode = (verifier_mode or self.verifier_mode or "morpho").lower().strip()
        if mode not in self.VALID_MODES:
            raise ValueError(
                f"Unknown verifier_mode '{mode}'. Choose 'morpho', 'baseline', or 'neural'."
            )
        if mode == "neural" and not self._neural_init_attempted:
            self._init_neural_verifier(self.checkpoint_path)

        # 1. AI Generation Risk & Generative Authenticity Axis T_gen
        ai_risk = self._get_ai_risk(t_clean)
        ai_r_clamped = max(0.0, min(1.0, float(ai_risk)))
        t_gen = max(0.0, min(1.0, 1.0 - ai_r_clamped))

        # 2. Extract Atomic Factual Claims
        atomic_claims = self.extractor.extract_claims(t_clean)

        # 3. Retrieve Evidence and Verify Claims (Morpho / Baseline / Neural)
        verification_results: List[ClaimVerificationResult] = []
        for claim in atomic_claims:
            evidence = self.retriever.retrieve(claim.text, top_k=3)

            if mode == "baseline":
                v_res = self.nli.verify_claim(claim, evidence)
                verification_results.append(v_res)
            else:
                best_cand, pred, raw_feats = self._select_best_evidence_and_predict(
                    claim.text, evidence, mode=mode
                )
                morpho_dict = self._build_morpho_dict(raw_feats)

                raw_label = str(pred.get("label", "NOT_ENOUGH_INFO")).upper().strip()
                if raw_label in ("REFUTES", "REFUTED"):
                    verdict = "REFUTED"
                elif raw_label in ("SUPPORTED", "SUPPORTS"):
                    verdict = "SUPPORTED"
                else:
                    verdict = "NOT ENOUGH INFO"

                conf = float(pred.get("confidence", 0.50))
                explanation = str(pred.get("explanation", ""))

                v_res = ClaimVerificationResult(
                    claim=claim,
                    verdict=verdict,
                    confidence=round(conf, 4),
                    evidence=evidence,
                    explanation=explanation,
                    morphological_features=morpho_dict
                )
                verification_results.append(v_res)

        # 4. Compute Continuous 2D Trust Matrix Metrics & Quadrants
        sup_count = sum(1 for c in verification_results if c.verdict == "SUPPORTED")
        ref_count = sum(1 for c in verification_results if c.verdict == "REFUTED")
        nei_count = sum(1 for c in verification_results if c.verdict == "NOT ENOUGH INFO")

        factual_risk = self.scorer.compute_factual_risk(verification_results)
        fact_r_clamped = max(0.0, min(1.0, float(factual_risk)))
        trust_risk = self.scorer.alpha * ai_r_clamped + (1.0 - self.scorer.alpha) * fact_r_clamped

        # Factual Veracity Score T_fact in [-1.0, 1.0]
        if not verification_results:
            t_fact = 0.0
        else:
            total_veracity = 0.0
            for c in verification_results:
                v = (c.verdict or "").upper().strip()
                if v in ("SUPPORTED", "SUPPORTS"):
                    sign_y = 1.0
                elif v in ("REFUTED", "REFUTES"):
                    sign_y = -1.0
                else:
                    sign_y = 0.0
                total_veracity += sign_y * float(c.confidence)
            t_fact = total_veracity / len(verification_results)

        t_fact = max(-1.0, min(1.0, float(t_fact)))

        # Continuous Composite Trust T(x) = sqrt(0.5 * (max(0, T_fact)^2 + T_gen^2))
        composite_trust = math.sqrt(0.5 * (max(0.0, t_fact) ** 2 + t_gen ** 2))
        composite_trust = max(0.0, min(1.0, float(composite_trust)))

        # Four-Quadrant Classification (Standard Cartesian Counter-Clockwise):
        # Q1: T_fact > 0 and T_gen >= 0.5 ("Verified Human Fact", Upper-Right)
        # Q2: T_fact <= 0 and T_gen >= 0.5 ("Human Misinformation", Upper-Left)
        # Q3: T_fact <= 0 and T_gen < 0.5 ("Hallucinatory AI Disinformation", Lower-Left)
        # Q4: T_fact > 0 and T_gen < 0.5 ("Accurate AI Synthesis", Lower-Right)
        if not verification_results:
            if t_gen >= 0.5:
                quadrant_code = "Q1"
                quadrant_verdict = "Verified Human Fact"
            else:
                quadrant_code = "Q4"
                quadrant_verdict = "Accurate AI Synthesis"
        else:
            if t_fact > 0.0:
                if t_gen >= 0.5:
                    quadrant_code = "Q1"
                    quadrant_verdict = "Verified Human Fact"
                else:
                    quadrant_code = "Q4"
                    quadrant_verdict = "Accurate AI Synthesis"
            else:
                if t_gen >= 0.5:
                    quadrant_code = "Q2"
                    quadrant_verdict = "Human Misinformation"
                else:
                    quadrant_code = "Q3"
                    quadrant_verdict = "Hallucinatory AI Disinformation"

        return DocumentTrustResult(
            doc_text=t_clean,
            ai_risk=round(ai_r_clamped, 4),
            factual_risk=round(fact_r_clamped, 4),
            trust_risk=round(trust_risk, 4),
            quadrant_verdict=quadrant_verdict,
            claims=verification_results,
            total_claims=len(verification_results),
            supported_count=sup_count,
            refuted_count=ref_count,
            nei_count=nei_count,
            t_fact=round(t_fact, 4),
            t_gen=round(t_gen, 4),
            composite_trust=round(composite_trust, 4),
            quadrant_code=quadrant_code
        )
