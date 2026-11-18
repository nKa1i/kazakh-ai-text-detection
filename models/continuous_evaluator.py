# -*- coding: utf-8 -*-
"""
models/continuous_evaluator.py: Before-vs-After Continuous Learning Evaluator and
Shadow Benchmark Regression Quarantine Engine.

Evaluates:
  1. Verified Human Social Media Comments (data/social_staged_v2/*.json):
     - OOV stem reduction (count and percentage)
     - Newly segmented / lexicon-recognized token occurrences
     - False-Positive Rate (FPR) at the active calibrated threshold
     - Mean dynamic morphology gate shift (Delta g = g_after - g_before)
  2. Phase 4 Cross-Domain Benchmark (data/kazai_bench_v2_cross_domain.json):
     - Asserts zero regression on aggregate ROC-AUC and FPR@95%TPR
     - Automatically quarantines any induced stem that causes a benchmark regression
"""

from __future__ import annotations

import datetime
import glob
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from fst_analyzer import COMMON_LOANWORD_ROOTS
from src.auto_fst.guard import RESERVED_NATIVE_ROOTS
from src.auto_fst.overlay import DynamicFSTOverlay, TWO_LETTER_NATIVE_ROOTS, UNINFLECTED_BASE_WORDS
from models.document_detector import ONNXDualStreamDetector
from models.domain_calibrator import DOMAIN_DISPLAY_LABELS, SUPPORTED_DOMAINS, DomainCalibrator, DomainMetrics
from models.heuristic_detector import OfflineHeuristicDetector
from src.models.kazakh_tokenizer import DeterministicKazakhTokenizer

DEFAULT_MODEL_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "models", "weights", "model_config.json")


_TOKEN_CLEAN_RE = re.compile(r"^[а-яёәіңғүұқөһА-ЯЁӘІҢҒҮҰҚӨҺa-zA-Z]+$", re.UNICODE)


@dataclass
class SocialAdaptationMetrics:
    """Before-vs-After adaptation metrics on verified human social comments."""
    batches_evaluated: int
    comments_evaluated: int
    total_root_tokens: int
    oov_stems_before: int
    oov_stems_after: int
    oov_reduction_count: int
    oov_reduction_rate: float
    newly_segmented_tokens: int
    newly_recognized_occurrences: int
    fpr_before: float
    fpr_after: float
    mean_ai_prob_before: float
    mean_ai_prob_after: float
    mean_gate_before: float
    mean_gate_after: float
    delta_gate: float
    mean_morph_weight_before: float
    mean_morph_weight_after: float
    inference_backend: str = "onnx"
    calibrated_threshold: float = 0.25

    def to_dict(self) -> Dict[str, Any]:
        return {
            "batches_evaluated": self.batches_evaluated,
            "comments_evaluated": self.comments_evaluated,
            "total_root_tokens": self.total_root_tokens,
            "oov_stems_before": self.oov_stems_before,
            "oov_stems_after": self.oov_stems_after,
            "oov_reduction_count": self.oov_reduction_count,
            "oov_reduction_rate": round(float(self.oov_reduction_rate), 4),
            "newly_segmented_tokens": self.newly_segmented_tokens,
            "newly_recognized_occurrences": self.newly_recognized_occurrences,
            "fpr_before": round(float(self.fpr_before), 4),
            "fpr_after": round(float(self.fpr_after), 4),
            "mean_ai_prob_before": round(float(self.mean_ai_prob_before), 4),
            "mean_ai_prob_after": round(float(self.mean_ai_prob_after), 4),
            "mean_gate_before": round(float(self.mean_gate_before), 4),
            "mean_gate_after": round(float(self.mean_gate_after), 4),
            "delta_gate": round(float(self.delta_gate), 4),
            "mean_morph_weight_before": round(float(self.mean_morph_weight_before), 4),
            "mean_morph_weight_after": round(float(self.mean_morph_weight_after), 4),
            "inference_backend": self.inference_backend,
            "calibrated_threshold": round(float(self.calibrated_threshold), 4),
        }


@dataclass
class ShadowBenchmarkMetrics:
    """Before-vs-After regression metrics on the Phase 4 5-Genre Cross-Domain Benchmark."""
    documents_evaluated: int
    roc_auc_before: float
    roc_auc_after: float
    fpr_at_95_tpr_before: float
    fpr_at_95_tpr_after: float
    f1_before: float
    f1_after: float
    accuracy_before: float
    accuracy_after: float
    zero_regression_verified: bool
    quarantined_stems: List[Dict[str, Any]] = field(default_factory=list)
    per_domain_after: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    inference_backend: str = "onnx"
    calibrated_threshold: float = 0.25

    def to_dict(self) -> Dict[str, Any]:
        return {
            "documents_evaluated": self.documents_evaluated,
            "roc_auc_before": round(float(self.roc_auc_before), 4),
            "roc_auc_after": round(float(self.roc_auc_after), 4),
            "fpr_at_95_tpr_before": round(float(self.fpr_at_95_tpr_before), 4),
            "fpr_at_95_tpr_after": round(float(self.fpr_at_95_tpr_after), 4),
            "f1_before": round(float(self.f1_before), 4),
            "f1_after": round(float(self.f1_after), 4),
            "accuracy_before": round(float(self.accuracy_before), 4),
            "accuracy_after": round(float(self.accuracy_after), 4),
            "zero_regression_verified": bool(self.zero_regression_verified),
            "quarantined_stems": list(self.quarantined_stems),
            "per_domain_after": dict(self.per_domain_after),
            "inference_backend": self.inference_backend,
            "calibrated_threshold": round(float(self.calibrated_threshold), 4),
        }


def _load_model_config(
    config_path: Optional[str] = None,
    strict: bool = False,
) -> Dict[str, Any]:
    path = config_path or DEFAULT_MODEL_CONFIG_PATH
    if strict:
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(f"Explicit model_config_path not found: {path}")
        try:
            with open(path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception as exc:
            raise ValueError(f"Failed to read explicit model_config_path '{path}': {exc}") from exc
        if not isinstance(cfg, dict):
            raise ValueError(f"Expected JSON object in model_config_path '{path}', got {type(cfg).__name__}")
        return cfg

    if path and os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            if isinstance(cfg, dict):
                return cfg
        except Exception:
            pass
    return {}


class ContinuousLearningEvaluator:
    """
    Executes automated Before-vs-After evaluation and shadow benchmark regression guarding
    for the Track 1 Continuous Learning Loop.
    """

    def __init__(
        self,
        staged_dir: str = "data/social_staged_v2",
        benchmark_path: str = "data/kazai_bench_v2_cross_domain.json",
        lexicon_path: str = "data/discovered_lexicon_v2.json",
        buffer_path: str = "data/sentinel_buffer_v2.json",
        eval_output_path: str = "data/continuous_learning_eval_v2.json",
        report_output_path: str = "docs/reports/2026-11-13-track1-continuous-learning-v2-report.md",
        calibrated_threshold: Optional[float] = None,
        use_onnx: bool = True,
        model_config_path: Optional[str] = None,
        onnx_model_path: Optional[str] = None,
    ) -> None:
        self.staged_dir = staged_dir
        self.benchmark_path = benchmark_path
        self.lexicon_path = lexicon_path
        self.buffer_path = buffer_path
        self.eval_output_path = eval_output_path
        self.report_output_path = report_output_path
        self.use_onnx = bool(use_onnx)
        explicit_config = model_config_path is not None
        self.model_config_path = model_config_path or DEFAULT_MODEL_CONFIG_PATH
        self.onnx_model_path = onnx_model_path
        self.inference_backend = "onnx" if self.use_onnx else "heuristic"
        self._cached_raw_tokenizer: Optional[DeterministicKazakhTokenizer] = None
        self._raw_tokenizer_checked: bool = False

        self._model_config = _load_model_config(
            self.model_config_path,
            strict=explicit_config and self.use_onnx,
        )
        self._max_seq_len: Optional[int] = (
            int(self._model_config["max_seq_len"]) if "max_seq_len" in self._model_config else None
        )
        self._vocab_size: Optional[int] = (
            int(self._model_config["vocab_size"]) if "vocab_size" in self._model_config else None
        )
        self._morpheme_vocab_size: Optional[int] = (
            int(self._model_config["morpheme_vocab_size"])
            if "morpheme_vocab_size" in self._model_config
            else None
        )

        if calibrated_threshold is None:
            if self.use_onnx:
                if explicit_config and "calibrated_threshold" not in self._model_config:
                    raise KeyError(
                        f"Explicit model_config_path missing 'calibrated_threshold': {self.model_config_path}"
                    )
                resolved_threshold = float(self._model_config.get("calibrated_threshold", 0.25))
            else:
                resolved_threshold = 0.9980
        else:
            resolved_threshold = float(calibrated_threshold)

        self.calibrated_threshold = float(resolved_threshold)
        self.calibrator = DomainCalibrator(default_threshold=self.calibrated_threshold, max_safe_fpr=0.05)

        self.base_known_roots: Set[str] = (
            {r.lower() for r in COMMON_LOANWORD_ROOTS}
            | {r.lower() for r in RESERVED_NATIVE_ROOTS}
            | {r.lower() for r in UNINFLECTED_BASE_WORDS}
            | {r.lower() for r in TWO_LETTER_NATIVE_ROOTS}
        )

    def _resolve_raw_tokenizer(self) -> Optional[DeterministicKazakhTokenizer]:
        if self._raw_tokenizer_checked:
            return self._cached_raw_tokenizer
        self._raw_tokenizer_checked = True
        candidate_dirs: List[str] = []
        if self.onnx_model_path:
            candidate_dirs.append(os.path.dirname(os.path.abspath(self.onnx_model_path)))
        if self.model_config_path:
            candidate_dirs.append(os.path.dirname(os.path.abspath(self.model_config_path)))
        candidate_dirs.append(os.path.dirname(DEFAULT_MODEL_CONFIG_PATH))

        seen: Set[str] = set()
        for d in candidate_dirs:
            if not d or d in seen:
                continue
            seen.add(d)
            vocab_cand = os.path.join(d, "vocab.json")
            if os.path.isfile(vocab_cand):
                self._cached_raw_tokenizer = DeterministicKazakhTokenizer.load(vocab_cand)
                return self._cached_raw_tokenizer
        return None

    def _make_detector(
        self, overlay: DynamicFSTOverlay
    ) -> Union[ONNXDualStreamDetector, OfflineHeuristicDetector]:
        """
        Instantiates the configured detector and hot-attaches a fresh DynamicFSTOverlay
        so newly promoted or quarantined roots take effect immediately.
        """
        if not self.use_onnx:
            return OfflineHeuristicDetector(
                calibrated_threshold=self.calibrated_threshold,
                fst_overlay=overlay,
            )

        det = ONNXDualStreamDetector(
            model_path=self.onnx_model_path,
            raw_tokenizer=self._resolve_raw_tokenizer(),
            calibrated_threshold=self.calibrated_threshold,
            max_seq_len=self._max_seq_len,
            vocab_size=self._vocab_size,
            morpheme_vocab_size=self._morpheme_vocab_size,
        )
        if not getattr(det, "is_onnx_active", False):
            err = getattr(det, "_last_inference_error", "ONNX Runtime session inactive")
            raise RuntimeError(
                f"ContinuousLearningEvaluator expected active ONNXDualStreamDetector, got inactive session: {err}"
            )

        det.calibrated_threshold = self.calibrated_threshold
        if hasattr(det, "aggregator") and det.aggregator is not None:
            det.aggregator.calibrated_threshold = self.calibrated_threshold
        if hasattr(det, "morpheme_tokenizer") and det.morpheme_tokenizer is not None:
            det.morpheme_tokenizer.fst = overlay
        if hasattr(det, "fallback_detector") and det.fallback_detector is not None:
            det.fallback_detector.fst = overlay
            if hasattr(det.fallback_detector, "_sync_loanword_set"):
                det.fallback_detector._sync_loanword_set()
        if hasattr(det, "profiler") and det.profiler is not None:
            det.profiler.fst = overlay
        return det

    @staticmethod
    def _extract_record_label(record: Dict[str, Any]) -> int:
        if "label" in record and record["label"] is not None:
            return int(record["label"])
        if "is_ai" in record and record["is_ai"] is not None:
            return 1 if bool(record["is_ai"]) else 0
        raise KeyError("Benchmark record missing 'label' or 'is_ai' ground truth.")

    def _load_verified_comments(self) -> Tuple[int, List[Dict[str, Any]]]:
        if not os.path.isdir(self.staged_dir):
            return 0, []
        batch_files = sorted(glob.glob(os.path.join(self.staged_dir, "batch_*.json")))
        batches_count = 0
        comments: List[Dict[str, Any]] = []
        for path in batch_files:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                continue
            if not data.get("verified", False):
                continue
            batches_count += 1
            for item in data.get("items", []):
                if item.get("verified") and not item.get("discarded"):
                    text = str(item.get("text_anonymized") or item.get("text") or "").strip()
                    if text:
                        comments.append(
                            {
                                "comment_id": str(item.get("comment_id", "")),
                                "post_id": str(item.get("post_id", "")),
                                "text": text,
                            }
                        )
        return batches_count, comments

    @staticmethod
    def _extract_segmented_roots(segmented_text: str) -> List[str]:
        roots: List[str] = []
        for tok in segmented_text.split():
            cleaned = tok.strip(".,!?;:\"'()[]«»—–…#@")
            if not cleaned or (cleaned.startswith("-") and len(cleaned) > 1):
                continue
            if len(cleaned) >= 3 and _TOKEN_CLEAN_RE.match(cleaned):
                roots.append(cleaned.lower())
        return roots

    def evaluate_social_comments(
        self,
        overlay_before: DynamicFSTOverlay,
        overlay_after: DynamicFSTOverlay,
    ) -> SocialAdaptationMetrics:
        batches_count, comments = self._load_verified_comments()
        if not comments:
            return SocialAdaptationMetrics(
                batches_evaluated=batches_count,
                comments_evaluated=0,
                total_root_tokens=0,
                oov_stems_before=0,
                oov_stems_after=0,
                oov_reduction_count=0,
                oov_reduction_rate=0.0,
                newly_segmented_tokens=0,
                newly_recognized_occurrences=0,
                fpr_before=0.0,
                fpr_after=0.0,
                mean_ai_prob_before=0.0,
                mean_ai_prob_after=0.0,
                mean_gate_before=0.5,
                mean_gate_after=0.5,
                delta_gate=0.0,
                mean_morph_weight_before=0.5,
                mean_morph_weight_after=0.5,
                inference_backend=self.inference_backend,
                calibrated_threshold=self.calibrated_threshold,
            )

        det_before = self._make_detector(overlay_before)
        det_after = self._make_detector(overlay_after)

        known_before = self.base_known_roots | {r.lower() for r in overlay_before.custom_lexicon.keys()}
        known_after = self.base_known_roots | {r.lower() for r in overlay_after.custom_lexicon.keys()}
        promoted_set = {r.lower() for r in overlay_after.custom_lexicon.keys()} - {
            r.lower() for r in overlay_before.custom_lexicon.keys()
        }

        total_roots = 0
        oov_before = 0
        oov_after = 0
        newly_segmented = 0
        newly_recognized = 0

        probs_before: List[float] = []
        probs_after: List[float] = []
        gates_before: List[float] = []
        gates_after: List[float] = []

        for item in comments:
            txt = item["text"]
            seg_b = overlay_before.analyze_and_segment(txt)
            seg_a = overlay_after.analyze_and_segment(txt)

            roots_b = self._extract_segmented_roots(seg_b)
            roots_a = self._extract_segmented_roots(seg_a)
            total_roots += len(roots_a)

            for rb in roots_b:
                if rb not in known_before:
                    oov_before += 1
            for ra in roots_a:
                if ra not in known_after:
                    oov_after += 1
                if ra in promoted_set:
                    newly_recognized += 1

            # Count individual words whose segmentation changed between before and after
            words_raw = txt.split()
            for w in words_raw:
                if overlay_before.analyze_and_segment(w) != overlay_after.analyze_and_segment(w):
                    newly_segmented += 1

            res_b = det_before.predict_document(txt)
            res_a = det_after.predict_document(txt)
            probs_before.append(float(res_b.document_ai_probability))
            probs_after.append(float(res_a.document_ai_probability))

            if self.use_onnx:
                if (
                    getattr(det_before, "_last_inference_backend", None) != "onnx"
                    or getattr(det_after, "_last_inference_backend", None) != "onnx"
                ):
                    raise RuntimeError(
                        "Expected active ONNX inference backend during social evaluation, got "
                        f"before={getattr(det_before, '_last_inference_backend', None)}, "
                        f"after={getattr(det_after, '_last_inference_backend', None)}"
                    )
                gate_b = (
                    sum(float(c.gate_value) for c in res_b.chunks) / len(res_b.chunks)
                    if res_b.chunks
                    else 0.5
                )
                gate_a = (
                    sum(float(c.gate_value) for c in res_a.chunks) / len(res_a.chunks)
                    if res_a.chunks
                    else 0.5
                )
            else:
                gate_b = float(det_before.compute_dynamic_gate(txt, segmented_text=seg_b))
                gate_a = float(det_after.compute_dynamic_gate(txt, segmented_text=seg_a))

            gates_before.append(gate_b)
            gates_after.append(gate_a)

        n_comm = float(len(comments))
        fp_b = sum(1 for p in probs_before if p >= self.calibrated_threshold)
        fp_a = sum(1 for p in probs_after if p >= self.calibrated_threshold)

        mean_g_b = sum(gates_before) / n_comm
        mean_g_a = sum(gates_after) / n_comm
        delta_g = mean_g_a - mean_g_b
        oov_red = max(0, oov_before - oov_after)
        oov_rate = oov_red / float(max(1, oov_before))

        return SocialAdaptationMetrics(
            batches_evaluated=batches_count,
            comments_evaluated=len(comments),
            total_root_tokens=total_roots,
            oov_stems_before=oov_before,
            oov_stems_after=oov_after,
            oov_reduction_count=oov_red,
            oov_reduction_rate=oov_rate,
            newly_segmented_tokens=newly_segmented,
            newly_recognized_occurrences=newly_recognized,
            fpr_before=fp_b / n_comm,
            fpr_after=fp_a / n_comm,
            mean_ai_prob_before=sum(probs_before) / n_comm,
            mean_ai_prob_after=sum(probs_after) / n_comm,
            mean_gate_before=mean_g_b,
            mean_gate_after=mean_g_a,
            delta_gate=delta_g,
            mean_morph_weight_before=1.0 - mean_g_b,
            mean_morph_weight_after=1.0 - mean_g_a,
            inference_backend=self.inference_backend,
            calibrated_threshold=self.calibrated_threshold,
        )

    def _score_benchmark_records(
        self,
        overlay: DynamicFSTOverlay,
        records: Sequence[Dict[str, Any]],
    ) -> Tuple[List[int], List[float]]:
        det = self._make_detector(overlay)
        y_true: List[int] = []
        y_scores: List[float] = []
        for rec in records:
            y_true.append(self._extract_record_label(rec))
            res = det.predict_document(rec["text"])
            if self.use_onnx and getattr(det, "_last_inference_backend", None) != "onnx":
                raise RuntimeError(
                    "Expected active ONNX inference backend during benchmark scoring, got "
                    f"{getattr(det, '_last_inference_backend', None)}"
                )
            y_scores.append(float(res.document_ai_probability))
        return y_true, y_scores

    def _quarantine_regressing_stems_with_scores(
        self,
        candidate_roots: Dict[str, dict],
        benchmark_records: Sequence[Dict[str, Any]],
        custom_scorer: Optional[Callable[[DynamicFSTOverlay, Sequence[Dict[str, Any]]], Tuple[List[int], List[float]]]] = None,
        base_metrics: Optional[DomainMetrics] = None,
    ) -> Tuple[Dict[str, dict], List[Dict[str, Any]], Optional[Tuple[List[int], List[float]]]]:
        """
        Verifies candidate_roots against benchmark_records and returns
        (accepted_roots, quarantined, full_overlay_scores_if_unmodified).
        """
        scorer = custom_scorer or self._score_benchmark_records

        if base_metrics is not None:
            base_m = base_metrics
        else:
            base_overlay = DynamicFSTOverlay(auto_load_discovered=False)
            y_true_b, y_scores_b = scorer(base_overlay, benchmark_records)
            base_m = self.calibrator.evaluate_domain_predictions("aggregate", y_true_b, y_scores_b)

        full_overlay = DynamicFSTOverlay(auto_load_discovered=False)
        for r, meta in candidate_roots.items():
            full_overlay.register_root(r, meta)
        y_true_a, y_scores_a = scorer(full_overlay, benchmark_records)
        full_m = self.calibrator.evaluate_domain_predictions("aggregate", y_true_a, y_scores_a)

        has_regression = (
            full_m.roc_auc < base_m.roc_auc - 1e-3
            or full_m.fpr_at_95_tpr > base_m.fpr_at_95_tpr
            or full_m.fpr_at_calibrated_tau > base_m.fpr_at_calibrated_tau
        )
        if not has_regression:
            return dict(candidate_roots), [], (y_true_a, y_scores_a)

        accepted: Dict[str, dict] = {}
        quarantined: List[Dict[str, Any]] = []

        for stem, meta in candidate_roots.items():
            test_overlay = DynamicFSTOverlay(auto_load_discovered=False)
            for k, v in accepted.items():
                test_overlay.register_root(k, v)
            test_overlay.register_root(stem, meta)

            yt, ys = scorer(test_overlay, benchmark_records)
            m = self.calibrator.evaluate_domain_predictions("aggregate", yt, ys)
            if (
                m.roc_auc < base_m.roc_auc - 1e-3
                or m.fpr_at_95_tpr > base_m.fpr_at_95_tpr
                or m.fpr_at_calibrated_tau > base_m.fpr_at_calibrated_tau
            ):
                quarantined.append(
                    {
                        "stem": stem,
                        "reason": (
                            f"Induced benchmark regression: ROC-AUC={m.roc_auc:.4f} (baseline {base_m.roc_auc:.4f}), "
                            f"FPR@95%TPR={m.fpr_at_95_tpr:.4f} (baseline {base_m.fpr_at_95_tpr:.4f}), "
                            f"FPR@tau={m.fpr_at_calibrated_tau:.4f} (baseline {base_m.fpr_at_calibrated_tau:.4f})"
                        ),
                    }
                )
            else:
                accepted[stem] = meta

        return accepted, quarantined, None

    def quarantine_regressing_stems(
        self,
        candidate_roots: Dict[str, dict],
        benchmark_records: Sequence[Dict[str, Any]],
        custom_scorer: Optional[Callable[[DynamicFSTOverlay, Sequence[Dict[str, Any]]], Tuple[List[int], List[float]]]] = None,
        base_metrics: Optional[DomainMetrics] = None,
    ) -> Tuple[Dict[str, dict], List[Dict[str, Any]]]:
        """
        Verifies candidate_roots against benchmark_records. If aggregate ROC-AUC drops or
        FPR@95%TPR / FPR@tau increases relative to the baseline overlay, isolates and
        quarantines the offending stem(s).
        """
        accepted, quarantined, _ = self._quarantine_regressing_stems_with_scores(
            candidate_roots=candidate_roots,
            benchmark_records=benchmark_records,
            custom_scorer=custom_scorer,
            base_metrics=base_metrics,
        )
        return accepted, quarantined

    def evaluate_and_quarantine_benchmark(
        self,
        overlay_before: DynamicFSTOverlay,
        overlay_after: DynamicFSTOverlay,
        dry_run: bool = False,
        persist_quarantine: bool = True,
    ) -> ShadowBenchmarkMetrics:
        with open(self.benchmark_path, "r", encoding="utf-8") as f:
            all_records = json.load(f)

        if dry_run:
            eval_records: List[Dict[str, Any]] = []
            for dom in SUPPORTED_DOMAINS:
                dom_recs = [r for r in all_records if r.get("domain") == dom]
                h_rec = next((r for r in dom_recs if self._extract_record_label(r) == 0), None)
                ai_rec = next((r for r in dom_recs if self._extract_record_label(r) == 1), None)
                if h_rec:
                    eval_records.append(h_rec)
                if ai_rec:
                    eval_records.append(ai_rec)
        else:
            eval_records = list(all_records)

        y_true_b, y_scores_b = self._score_benchmark_records(overlay_before, eval_records)
        base_m = self.calibrator.evaluate_domain_predictions("aggregate", y_true_b, y_scores_b)

        if not overlay_before.custom_lexicon and not overlay_after.custom_lexicon:
            accepted_roots, quarantined = {}, []
            full_scores: Optional[Tuple[List[int], List[float]]] = (y_true_b, y_scores_b)
        else:
            accepted_roots, quarantined, full_scores = self._quarantine_regressing_stems_with_scores(
                overlay_after.custom_lexicon,
                eval_records,
                base_metrics=base_m,
            )

        if quarantined:
            overlay_after.custom_lexicon = accepted_roots
            overlay_after._refresh_roots()
            if persist_quarantine and not dry_run:
                overlay_after.save_to_json(self.lexicon_path)

        per_domain_after: Dict[str, Dict[str, Any]] = {}
        all_yt: List[int] = []
        all_ys: List[float] = []

        if not quarantined and full_scores is not None:
            cached_yt, cached_ys = full_scores
            dom_yt_map: Dict[str, List[int]] = {dom: [] for dom in SUPPORTED_DOMAINS}
            dom_ys_map: Dict[str, List[float]] = {dom: [] for dom in SUPPORTED_DOMAINS}
            for rec, yt_val, ys_val in zip(eval_records, cached_yt, cached_ys):
                dom = rec.get("domain")
                if dom in dom_yt_map:
                    dom_yt_map[dom].append(yt_val)
                    dom_ys_map[dom].append(ys_val)
                    all_yt.append(yt_val)
                    all_ys.append(ys_val)
            for dom in SUPPORTED_DOMAINS:
                yt = dom_yt_map[dom]
                ys = dom_ys_map[dom]
                if not yt:
                    continue
                dm = self.calibrator.evaluate_domain_predictions(dom, yt, ys).to_dict()
                dm["genre_label"] = DOMAIN_DISPLAY_LABELS[dom]["en"]
                dm["num_records"] = len(yt)
                per_domain_after[dom] = dm
        else:
            det_after = self._make_detector(overlay_after)
            for dom in SUPPORTED_DOMAINS:
                dom_recs = [r for r in eval_records if r.get("domain") == dom]
                if not dom_recs:
                    continue
                yt = [self._extract_record_label(r) for r in dom_recs]
                ys: List[float] = []
                for r in dom_recs:
                    res = det_after.predict_document(r["text"])
                    if self.use_onnx and getattr(det_after, "_last_inference_backend", None) != "onnx":
                        raise RuntimeError(
                            "Expected active ONNX inference backend during domain evaluation, got "
                            f"{getattr(det_after, '_last_inference_backend', None)}"
                        )
                    ys.append(float(res.document_ai_probability))
                all_yt.extend(yt)
                all_ys.extend(ys)
                dm = self.calibrator.evaluate_domain_predictions(dom, yt, ys).to_dict()
                dm["genre_label"] = DOMAIN_DISPLAY_LABELS[dom]["en"]
                dm["num_records"] = len(dom_recs)
                per_domain_after[dom] = dm

        after_m = self.calibrator.evaluate_domain_predictions("aggregate", all_yt, all_ys)
        zero_reg = bool(
            after_m.roc_auc >= base_m.roc_auc - 1e-3
            and after_m.fpr_at_95_tpr <= base_m.fpr_at_95_tpr
            and after_m.fpr_at_calibrated_tau <= base_m.fpr_at_calibrated_tau
        )

        return ShadowBenchmarkMetrics(
            documents_evaluated=len(eval_records),
            roc_auc_before=base_m.roc_auc,
            roc_auc_after=after_m.roc_auc,
            fpr_at_95_tpr_before=base_m.fpr_at_95_tpr,
            fpr_at_95_tpr_after=after_m.fpr_at_95_tpr,
            f1_before=base_m.f1_score,
            f1_after=after_m.f1_score,
            accuracy_before=base_m.accuracy,
            accuracy_after=after_m.accuracy,
            zero_regression_verified=zero_reg,
            quarantined_stems=quarantined,
            per_domain_after=per_domain_after,
            inference_backend=self.inference_backend,
            calibrated_threshold=self.calibrated_threshold,
        )

    def render_markdown_report(self, eval_payload: Dict[str, Any]) -> str:
        """
        Generates a publication-ready Markdown evaluation report with LaTeX table (zero emojis).
        """
        social = eval_payload["social_adaptation"]
        bench = eval_payload["shadow_benchmark"]
        lex_summary = eval_payload["lexicon_summary"]
        tau = float(eval_payload["calibrated_threshold"])
        backend = str(eval_payload.get("inference_backend", self.inference_backend))

        lines = [
            "# Track 1: Continuous Learning & Dynamic FST Lexicon Adaptation Report",
            "",
            "## 1. Executive Summary",
            "",
            f"- **Evaluation Timestamp:** `{eval_payload['evaluated_at']}`",
            f"- **Inference Backend:** `{backend}` (`calibrated_threshold = {tau:.4f}`)",
            f"- **Verified Social Batches Evaluated:** `{social['batches_evaluated']}` (`{social['comments_evaluated']}` verified human comments)",
            f"- **Promoted Novel Stems Active in Overlay:** `{lex_summary['promoted_roots_count']}` (`{', '.join(lex_summary['promoted_roots'])}`)",
            f"- **Pending Persistent Buffer Candidates:** `{lex_summary['pending_buffer_count']}`",
            f"- **Social OOV Stem Occurrences (Before -> After):** `{social['oov_stems_before']} -> {social['oov_stems_after']}` (`-{social['oov_reduction_count']}` stems, `{social['oov_reduction_rate'] * 100.0:.2f}%` reduction)",
            f"- **Dynamic Morphology Gate Shift (Delta g):** `{social['mean_gate_before']:.4f} -> {social['mean_gate_after']:.4f}` (`{social['delta_gate']:+.4f}`, increasing morphological stream weight $1 - g$ from `{social['mean_morph_weight_before']:.4f}` to `{social['mean_morph_weight_after']:.4f}`)",
            f"- **Phase 4 Cross-Domain Shadow Benchmark Guard (`{bench['documents_evaluated']}` Docs):** `ROC-AUC = {bench['roc_auc_after']:.4f}`, `FPR@95%TPR = {bench['fpr_at_95_tpr_after']:.4f}`, `Zero Regression Verified = {bench['zero_regression_verified']}`",
            "",
            "---",
            "",
            "## 2. Before-vs-After Adaptation on Verified Human Social Media Comments",
            "",
            "| Metric | Before (Static FST Baseline) | After (Continuous FST Overlay) | Delta / Shift |",
            "| :--- | :---: | :---: | :---: |",
            f"| Verified Human Comments ($N$) | {social['comments_evaluated']} | {social['comments_evaluated']} | 0 |",
            f"| OOV Stem Occurrences | {social['oov_stems_before']} | {social['oov_stems_after']} | -{social['oov_reduction_count']} (-{social['oov_reduction_rate'] * 100.0:.2f}%) |",
            f"| Newly Recognized Stem Occurrences | 0 | {social['newly_recognized_occurrences']} | +{social['newly_recognized_occurrences']} |",
            f"| Newly Segmented Surface Tokens | 0 | {social['newly_segmented_tokens']} | +{social['newly_segmented_tokens']} |",
            f"| Human False-Positive Rate ($\\tau = {tau:.4f}$) | {social['fpr_before']:.4f} | {social['fpr_after']:.4f} | {social['fpr_after'] - social['fpr_before']:+.4f} |",
            f"| Mean Context Gate Weight ($g$) | {social['mean_gate_before']:.4f} | {social['mean_gate_after']:.4f} | {social['delta_gate']:+.4f} |",
            f"| Mean Morphological Stream Weight ($1 - g$) | {social['mean_morph_weight_before']:.4f} | {social['mean_morph_weight_after']:.4f} | {social['mean_morph_weight_after'] - social['mean_morph_weight_before']:+.4f} |",
            "",
            "---",
            "",
            "## 3. Phase 4 5-Genre Cross-Domain Shadow Benchmark Verification",
            "",
            "| Domain Key | Genre Name | N | ROC-AUC (After) | FPR@95%TPR (After) | Macro-F1 (After) | Accuracy (After) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]

        for dom in SUPPORTED_DOMAINS:
            dm = bench["per_domain_after"].get(dom, {})
            lines.append(
                f"| `{dom}` | {dm.get('genre_label', dom)} | {dm.get('num_records', 0)} | "
                f"{dm.get('roc_auc', 0.0):.4f} | {dm.get('fpr_at_95_tpr', 0.0):.4f} | "
                f"{dm.get('f1_score', 0.0):.4f} | {dm.get('accuracy', 0.0):.4f} |"
            )

        lines.extend(
            [
                f"| **Aggregate** | **All 5 Genres** | **{bench['documents_evaluated']}** | "
                f"**{bench['roc_auc_after']:.4f}** | **{bench['fpr_at_95_tpr_after']:.4f}** | "
                f"**{bench['f1_after']:.4f}** | **{bench['accuracy_after']:.4f}** |",
                "",
                "---",
                "",
                "## 4. Promoted Discovered Lexicon Inventory",
                "",
                "| Canonical Root | Vowel Harmony | Coda Class | Promotion Rule | Distinct Posts | Observed Affixes |",
                "| :--- | :---: | :---: | :--- | :---: | :--- |",
            ]
        )

        for root, meta in sorted(lex_summary.get("roots_detail", {}).items()):
            aff_str = ", ".join(f"-{a.lstrip('-')}" for a in meta.get("observed_affixes", []))
            lines.append(
                f"| `{root}` | {meta.get('harmony', 'hard')} | {meta.get('coda', 'voiced')} | "
                f"`{meta.get('promotion_rule', 'cross_post_recurrence')}` | "
                f"{meta.get('distinct_posts', 1)} | `{aff_str}` |"
            )

        lines.extend(
            [
                "",
                "---",
                "",
                "## 5. LaTeX Table for Thesis & Manuscript Inclusion",
                "",
                "```latex",
                "\\begin{table}[htbp]",
                "\\centering",
                f"\\caption{{Before-vs-After Continuous FST Lexicon Adaptation on Verified Kazakh Social Comments and {bench['documents_evaluated']}-Document Shadow Benchmark ($\\tau = {tau:.4f}$, backend={backend}).}}",
                "\\label{tab:continuous_learning_before_after}",
                "\\begin{tabular}{lccc}",
                "\\hline",
                "\\textbf{Evaluation Dimension / Metric} & \\textbf{Before (Static FST)} & \\textbf{After (Auto-FST Loop)} & \\textbf{$\\Delta$ Shift} \\\\",
                "\\hline",
                f"Social OOV Stem Occurrences ($N={social['comments_evaluated']}$) & {social['oov_stems_before']} & {social['oov_stems_after']} & -{social['oov_reduction_count']} (-{social['oov_reduction_rate'] * 100.0:.1f}\\%) \\\\",
                f"Newly Recognized Stem Occurrences & 0 & {social['newly_recognized_occurrences']} & +{social['newly_recognized_occurrences']} \\\\",
                f"Newly Segmented Surface Tokens & 0 & {social['newly_segmented_tokens']} & +{social['newly_segmented_tokens']} \\\\",
                f"Mean Context Gate Weight ($g$) & {social['mean_gate_before']:.4f} & {social['mean_gate_after']:.4f} & {social['delta_gate']:+.4f} \\\\",
                f"Mean Morphological Stream Weight ($1 - g$) & {social['mean_morph_weight_before']:.4f} & {social['mean_morph_weight_after']:.4f} & {social['mean_morph_weight_after'] - social['mean_morph_weight_before']:+.4f} \\\\",
                f"Social Human FPR ($\\tau = {tau:.4f}$) & {social['fpr_before']:.4f} & {social['fpr_after']:.4f} & {social['fpr_after'] - social['fpr_before']:+.4f} \\\\",
                f"5-Genre Benchmark ROC-AUC ($N={bench['documents_evaluated']}$) & {bench['roc_auc_before']:.4f} & {bench['roc_auc_after']:.4f} & {bench['roc_auc_after'] - bench['roc_auc_before']:+.4f} \\\\",
                f"5-Genre Benchmark FPR@95\\%TPR & {bench['fpr_at_95_tpr_before']:.4f} & {bench['fpr_at_95_tpr_after']:.4f} & {bench['fpr_at_95_tpr_after'] - bench['fpr_at_95_tpr_before']:+.4f} \\\\",
                "\\hline",
                "\\end{tabular}",
                "\\end{table}",
                "```",
                "",
            ]
        )

        return "\n".join(lines)

    @staticmethod
    def _write_file_atomic(target_path: str, content: str) -> None:
        target_dir = os.path.dirname(os.path.abspath(target_path))
        os.makedirs(target_dir, exist_ok=True)
        tmp_fd, tmp_path = tempfile.mkstemp(dir=target_dir, prefix="eval_out_", suffix=".tmp")
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                f.write(content)
            os.replace(tmp_path, target_path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def run_evaluation(
        self,
        dry_run_benchmark: bool = False,
        persist_outputs: bool = True,
    ) -> Dict[str, Any]:
        """
        Executes full Before-vs-After evaluation and writes JSON + Markdown artifacts.
        """
        overlay_before = DynamicFSTOverlay(
            lexicon_path=self.lexicon_path,
            auto_load_discovered=False,
        )
        overlay_after = DynamicFSTOverlay(
            lexicon_path=self.lexicon_path,
            auto_load_discovered=True,
        )

        # 1. Shadow benchmark evaluation & regression quarantine first
        bench_metrics = self.evaluate_and_quarantine_benchmark(
            overlay_before=overlay_before,
            overlay_after=overlay_after,
            dry_run=dry_run_benchmark,
            persist_quarantine=persist_outputs,
        )

        # 2. Social media Before-vs-After evaluation using verified roots
        social_metrics = self.evaluate_social_comments(
            overlay_before=overlay_before,
            overlay_after=overlay_after,
        )

        pending_buffer_count = 0
        if os.path.isfile(self.buffer_path):
            try:
                with open(self.buffer_path, "r", encoding="utf-8") as f:
                    buf_data = json.load(f)
                pending_buffer_count = int(buf_data.get("pending_count", len(buf_data.get("candidates", {}))))
            except Exception:
                pending_buffer_count = 0

        payload: Dict[str, Any] = {
            "evaluated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "inference_backend": self.inference_backend,
            "calibrated_threshold": round(self.calibrated_threshold, 4),
            "lexicon_summary": {
                "promoted_roots_count": len(overlay_after.custom_lexicon),
                "promoted_roots": sorted(list(overlay_after.custom_lexicon.keys())),
                "pending_buffer_count": pending_buffer_count,
                "roots_detail": overlay_after.custom_lexicon,
            },
            "social_adaptation": social_metrics.to_dict(),
            "shadow_benchmark": bench_metrics.to_dict(),
        }

        if persist_outputs:
            self._write_file_atomic(
                self.eval_output_path,
                json.dumps(payload, ensure_ascii=False, indent=2),
            )
            report_md = self.render_markdown_report(payload)
            self._write_file_atomic(self.report_output_path, report_md)

        return payload
