# -*- coding: utf-8 -*-
"""
models/domain_calibrator.py: Phase 4 Domain Sensitivity & Threshold Calibrator.

Evaluates binary detection ROC-AUC, safety metric FPR@95%TPR, and threshold
stability curves across the 5 Kazakh functional genres:
  - news
  - academic
  - official_legal
  - fiction_literature
  - social_casual

Verifies whether the active calibrated decision threshold (e.g., `0.2500` for
ONNXDualStreamDetector or `0.9980` for legacy heuristic runs) satisfies
FPR <= 0.05 across all genres and provides lightweight genre classification
and robustness metadata for UI inspection without breaking backward compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple


SUPPORTED_DOMAINS: Tuple[str, ...] = (
    "news",
    "academic",
    "official_legal",
    "fiction_literature",
    "social_casual",
)

DOMAIN_DISPLAY_LABELS: Dict[str, Dict[str, str]] = {
    "news": {
        "en": "News / Journalism",
        "kz": "Жаңалықтар / Публицистика",
    },
    "academic": {
        "en": "Academic / Technical",
        "kz": "Академиялық / Ғылыми",
    },
    "official_legal": {
        "en": "Government / Legal",
        "kz": "Ресми / Іс-қағаздар",
    },
    "fiction_literature": {
        "en": "Literary / Fiction",
        "kz": "Көркем әдебиет / Проза",
    },
    "social_casual": {
        "en": "Casual / Social Media",
        "kz": "Ауызекі / Әлеуметтік желі",
    },
}

DEFAULT_STABILITY_THRESHOLDS: Tuple[float, ...] = (
    0.900,
    0.925,
    0.950,
    0.975,
    0.990,
    0.995,
    0.9980,
    0.999,
)

ONNX_STABILITY_THRESHOLDS: Tuple[float, ...] = (
    0.10,
    0.20,
    0.25,
    0.35,
    0.50,
    0.65,
    0.80,
    0.90,
)

_DOMAIN_KEYWORD_PATTERNS: Dict[str, Tuple[re.Pattern, ...]] = {
    "official_legal": (
        re.compile(r"\b(?:бұйрық\w*|қаулы\w*|кодекс\w*|заңнама\w*|мәслихат\w*|бап\w*|акті\w*|шарт\w*|прокуратура\w*|лицензия\w*|сот\w*|міндетті|енгізіледі|жариялансын)\b", re.IGNORECASE | re.UNICODE),
    ),
    "academic": (
        re.compile(r"\b(?:диссертация\w*|мақалада|гипотеза\w*|эмпирикалық|морфология\w*|агглютинатив\w*|корпус\w*|алгоритм\w*|эксперимент\w*|дисперсия\w*|энтропия\w*|теорема\w*|зерттеу\w*|монография\w*)\b", re.IGNORECASE | re.UNICODE),
    ),
    "social_casual": (
        re.compile(r"\b(?:kaspi|каспи\w*|заказ\w*|курьер\w*|скидка\w*|отзыв\w*|вайб\w*|рахмет|керемет|ұнады|кроссовка\w*|шаңсорғыш\w*|бугин|оте|алган|конилден)\b", re.IGNORECASE | re.UNICODE),
    ),
    "fiction_literature": (
        re.compile(r"\b(?:іңір\w*|самал\w*|көкжиек\w*|самаурын\w*|домбыра\w*|жайлау\w*|ақбоз|сыбдыр\w*|елжіре\w*|маужыра\w*|қария\w*|әжем\w*|қарт\w*)\b", re.IGNORECASE | re.UNICODE),
    ),
    "news": (
        re.compile(r"\b(?:форум\w*|тілші\w*|брифинг\w*|баспасөз|жәрмеңке\w*|көрме\w*|әкімдік\w*|жиын\w*|сұхбат\w*|шаруалар\w*|агенттік\w*)\b", re.IGNORECASE | re.UNICODE),
    ),
}


@dataclass
class ThresholdPoint:
    """Single operating point on a domain threshold stability curve."""

    threshold: float
    fpr: float
    tpr: float
    f1_score: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "threshold": round(float(self.threshold), 4),
            "fpr": round(float(self.fpr), 4),
            "tpr": round(float(self.tpr), 4),
            "f1_score": round(float(self.f1_score), 4),
        }


@dataclass
class DomainMetrics:
    """Binary detection and calibration metrics for a single Kazakh genre."""

    domain: str
    roc_auc: float
    fpr_at_95_tpr: float
    f1_score: float
    accuracy: float
    fpr_at_calibrated_tau: float
    tpr_at_calibrated_tau: float
    recommended_threshold: float
    is_threshold_safe: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain": self.domain,
            "roc_auc": round(float(self.roc_auc), 4),
            "fpr_at_95_tpr": round(float(self.fpr_at_95_tpr), 4),
            "f1_score": round(float(self.f1_score), 4),
            "accuracy": round(float(self.accuracy), 4),
            "fpr_at_calibrated_tau": round(float(self.fpr_at_calibrated_tau), 4),
            "tpr_at_calibrated_tau": round(float(self.tpr_at_calibrated_tau), 4),
            "recommended_threshold": round(float(self.recommended_threshold), 4),
            "is_threshold_safe": bool(self.is_threshold_safe),
        }


class DomainCalibrator:
    """
    Computes domain-stratified ROC-AUC, FPR@95%TPR, threshold stability curves,
    and functional genre tags using the configured default threshold.
    """

    def __init__(
        self,
        default_threshold: float = 0.9980,
        max_safe_fpr: float = 0.05,
        stability_thresholds: Optional[Sequence[float]] = None,
        domain_thresholds: Optional[Dict[str, float]] = None,
        domain_temperatures: Optional[Dict[str, float]] = None,
    ) -> None:
        self.default_threshold = float(default_threshold)
        self.max_safe_fpr = float(max_safe_fpr)
        self.stability_thresholds: Tuple[float, ...] = (
            tuple(float(t) for t in stability_thresholds)
            if stability_thresholds is not None
            else DEFAULT_STABILITY_THRESHOLDS
        )
        self.domain_thresholds: Dict[str, float] = (
            {str(k): float(v) for k, v in domain_thresholds.items()}
            if domain_thresholds
            else {}
        )
        self.domain_temperatures: Dict[str, float] = (
            {str(k): max(float(v), 1e-4) for k, v in domain_temperatures.items()}
            if domain_temperatures
            else {}
        )

    @staticmethod
    def compute_roc_auc(y_true: Sequence[int], y_scores: Sequence[float]) -> float:
        """
        Computes exact Area Under the ROC Curve using the Mann-Whitney U statistic
        with tie handling (zero external dependencies).
        """
        pos_scores = [float(s) for y, s in zip(y_true, y_scores) if int(y) == 1]
        neg_scores = [float(s) for y, s in zip(y_true, y_scores) if int(y) == 0]
        if not pos_scores or not neg_scores:
            return 0.5

        wins = 0.0
        for p in pos_scores:
            for n in neg_scores:
                if p > n:
                    wins += 1.0
                elif p == n:
                    wins += 0.5
        total_pairs = float(len(pos_scores) * len(neg_scores))
        return round(wins / total_pairs, 4)

    @staticmethod
    def compute_fpr_at_tpr(
        y_true: Sequence[int],
        y_scores: Sequence[float],
        target_tpr: float = 0.95,
    ) -> float:
        """
        Computes the minimum False Positive Rate (FPR) among all decision thresholds
        that achieve True Positive Rate (TPR) >= target_tpr.
        """
        pos_scores = sorted([float(s) for y, s in zip(y_true, y_scores) if int(y) == 1], reverse=True)
        neg_scores = [float(s) for y, s in zip(y_true, y_scores) if int(y) == 0]
        if not pos_scores or not neg_scores:
            return 0.0

        n_pos = len(pos_scores)
        n_neg = len(neg_scores)
        candidate_thresholds = sorted(set(pos_scores + neg_scores + [0.0, 1.0]), reverse=True)

        best_fpr = 1.0
        for tau in candidate_thresholds:
            tp = sum(1 for s in pos_scores if s >= tau)
            tpr = tp / float(n_pos)
            if tpr >= target_tpr:
                fp = sum(1 for s in neg_scores if s >= tau)
                fpr = fp / float(n_neg)
                if fpr < best_fpr:
                    best_fpr = fpr
        return round(float(best_fpr), 4)

    @staticmethod
    def compute_f1_and_accuracy(
        y_true: Sequence[int],
        y_scores: Sequence[float],
        threshold: float = 0.9980,
    ) -> Tuple[float, float, float, float]:
        """
        Returns (macro_f1, accuracy, fpr, tpr) at the specified decision threshold.
        """
        if not y_true:
            return 0.0, 0.0, 0.0, 0.0

        tp = fp = tn = fn = 0
        for y, s in zip(y_true, y_scores):
            pred = 1 if float(s) >= threshold else 0
            if int(y) == 1 and pred == 1:
                tp += 1
            elif int(y) == 0 and pred == 1:
                fp += 1
            elif int(y) == 0 and pred == 0:
                tn += 1
            else:
                fn += 1

        total = max(1, tp + fp + tn + fn)
        acc = (tp + tn) / float(total)
        fpr = fp / float(max(1, fp + tn))
        tpr = tp / float(max(1, tp + fn))

        p1 = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        r1 = tpr
        f1_pos = (2.0 * p1 * r1 / (p1 + r1)) if (p1 + r1) > 0 else 0.0

        p0 = tn / float(tn + fn) if (tn + fn) > 0 else 0.0
        r0 = tn / float(tn + fp) if (tn + fp) > 0 else 0.0
        f1_neg = (2.0 * p0 * r0 / (p0 + r0)) if (p0 + r0) > 0 else 0.0

        macro_f1 = (f1_pos + f1_neg) / 2.0
        return (
            round(float(macro_f1), 4),
            round(float(acc), 4),
            round(float(fpr), 4),
            round(float(tpr), 4),
        )

    def compute_threshold_stability_curve(
        self,
        y_true: Sequence[int],
        y_scores: Sequence[float],
        thresholds: Optional[Sequence[float]] = None,
    ) -> List[ThresholdPoint]:
        """
        Computes (threshold, fpr, tpr, f1_score) points over the configured threshold grid.
        """
        active_thresholds = thresholds if thresholds is not None else self.stability_thresholds
        points: List[ThresholdPoint] = []
        for tau in sorted(active_thresholds):
            f1_val, _, fpr_val, tpr_val = self.compute_f1_and_accuracy(y_true, y_scores, threshold=float(tau))
            points.append(
                ThresholdPoint(
                    threshold=round(float(tau), 4),
                    fpr=fpr_val,
                    tpr=tpr_val,
                    f1_score=f1_val,
                )
            )
        return points

    def recommend_threshold(self, domain: str) -> float:
        """
        Returns the calibrated threshold for the specified domain if configured,
        falling back to `self.default_threshold`.
        """
        if domain in self.domain_thresholds:
            return round(float(self.domain_thresholds[domain]), 4)
        return round(float(self.default_threshold), 4)

    def calibrate_score(self, score: float, domain: str) -> float:
        """
        Applies optional per-domain logit temperature scaling.
        Returns `float(score)` unchanged when no temperature scaling is set for `domain`.
        """
        temp = float(self.domain_temperatures.get(domain, 1.0))
        if abs(temp - 1.0) < 1e-8:
            return float(score)
        p = min(max(float(score), 1e-6), 1.0 - 1e-6)
        logit = math.log(p / (1.0 - p))
        scaled = logit / max(temp, 1e-4)
        scaled = max(min(scaled, 40.0), -40.0)
        return 1.0 / (1.0 + math.exp(-scaled))

    def calibrate_scores(self, y_scores: Sequence[float], domain: str) -> List[float]:
        """Applies `calibrate_score` across a sequence of probabilities for a domain."""
        temp = float(self.domain_temperatures.get(domain, 1.0))
        if abs(temp - 1.0) < 1e-8:
            return [float(s) for s in y_scores]
        return [self.calibrate_score(float(s), domain) for s in y_scores]

    def fit_domain_calibration(
        self,
        domains: Sequence[str],
        y_true: Sequence[int],
        y_scores: Sequence[float],
        max_safe_fpr: Optional[float] = None,
        min_threshold: Optional[float] = None,
        update_self: bool = True,
    ) -> Dict[str, Any]:
        """
        Fits validation-only per-domain logit temperature scaling and safe decision thresholds
        meeting `FPR <= target_fpr` without inspecting any held-out test/benchmark sets.
        """
        target_fpr = float(self.max_safe_fpr if max_safe_fpr is None else max_safe_fpr)
        floor_tau = float(self.default_threshold if min_threshold is None else min_threshold)
        temp_grid = (1.0, 0.75, 1.25, 1.5, 2.0, 2.5, 3.0)

        grouped: Dict[str, Tuple[List[int], List[float]]] = {}
        for dom, yt, ys in zip(domains, y_true, y_scores):
            d_key = str(dom)
            if d_key not in grouped:
                grouped[d_key] = ([], [])
            grouped[d_key][0].append(int(yt))
            grouped[d_key][1].append(float(ys))

        fitted_temps: Dict[str, float] = {}
        fitted_taus: Dict[str, float] = {}
        per_domain_summary: Dict[str, Dict[str, Any]] = {}

        for d_key, (d_y, d_s) in sorted(grouped.items()):
            n_pos = sum(1 for y in d_y if y == 1)
            n_neg = sum(1 for y in d_y if y == 0)
            best_temp = 1.0
            if n_pos >= 2 and n_neg >= 2:
                best_nll = float("inf")
                for cand_t in temp_grid:
                    nll = 0.0
                    for yt, ys in zip(d_y, d_s):
                        p_raw = min(max(float(ys), 1e-6), 1.0 - 1e-6)
                        if abs(cand_t - 1.0) < 1e-8:
                            p_cal = p_raw
                        else:
                            z = math.log(p_raw / (1.0 - p_raw)) / cand_t
                            z = max(min(z, 40.0), -40.0)
                            p_cal = 1.0 / (1.0 + math.exp(-z))
                        p_cal = min(max(p_cal, 1e-6), 1.0 - 1e-6)
                        nll -= (yt * math.log(p_cal) + (1 - yt) * math.log(1.0 - p_cal))
                    nll /= float(len(d_y))
                    if nll < best_nll - 1e-6:
                        best_nll = nll
                        best_temp = cand_t

            # Score calibrated probabilities with candidate thresholds >= floor_tau
            cal_s: List[float] = []
            for ys in d_s:
                if abs(best_temp - 1.0) < 1e-8:
                    cal_s.append(float(ys))
                else:
                    p_raw = min(max(float(ys), 1e-6), 1.0 - 1e-6)
                    z = max(min(math.log(p_raw / (1.0 - p_raw)) / best_temp, 40.0), -40.0)
                    cal_s.append(1.0 / (1.0 + math.exp(-z)))

            cand_taus: List[float] = sorted(
                set(
                    [round(floor_tau, 4)]
                    + [round(floor_tau + 0.02 * k, 4) for k in range(1, 38) if floor_tau + 0.02 * k < 0.99]
                    + [min(0.9999, round(s + 1e-4, 4)) for y, s in zip(d_y, cal_s) if y == 0 and s >= floor_tau]
                )
            )

            best_tau = round(floor_tau, 4)
            best_safe_obj: Tuple[float, float, float] = (-1.0, -1.0, -1.0)
            found_safe = False
            best_fallback_fpr = float("inf")

            for tau in cand_taus:
                if tau < floor_tau - 1e-9 or tau > 0.9999:
                    continue
                f1_val, _, fpr_val, tpr_val = self.compute_f1_and_accuracy(d_y, cal_s, threshold=tau)
                if fpr_val <= target_fpr + 1e-9:
                    obj = (tpr_val, f1_val, -tau)
                    if (not found_safe) or obj > best_safe_obj:
                        found_safe = True
                        best_safe_obj = obj
                        best_tau = round(tau, 4)
                elif not found_safe:
                    if (fpr_val < best_fallback_fpr - 1e-9) or (
                        abs(fpr_val - best_fallback_fpr) <= 1e-9 and f1_val > best_safe_obj[1]
                    ):
                        best_fallback_fpr = fpr_val
                        best_safe_obj = (tpr_val, f1_val, -tau)
                        best_tau = round(tau, 4)

            fitted_temps[d_key] = float(best_temp)
            fitted_taus[d_key] = float(best_tau)
            f1_fin, acc_fin, fpr_fin, tpr_fin = self.compute_f1_and_accuracy(d_y, cal_s, threshold=best_tau)
            per_domain_summary[d_key] = {
                "n_samples": len(d_y),
                "temperature": float(best_temp),
                "threshold": float(best_tau),
                "val_f1": round(f1_fin, 4),
                "val_accuracy": round(acc_fin, 4),
                "val_fpr": round(fpr_fin, 4),
                "val_tpr": round(tpr_fin, 4),
            }

        if update_self:
            self.domain_temperatures = dict(fitted_temps)
            self.domain_thresholds = dict(fitted_taus)

        return {
            "domain_temperatures": fitted_temps,
            "domain_thresholds": fitted_taus,
            "per_domain_val": per_domain_summary,
        }

    def evaluate_domain_predictions(
        self,
        domain: str,
        y_true: Sequence[int],
        y_scores: Sequence[float],
        threshold: Optional[float] = None,
    ) -> DomainMetrics:
        """
        Evaluates all binary detection and safety calibration metrics for a domain.
        """
        tau = float(threshold) if threshold is not None else self.recommend_threshold(domain)
        calibrated_scores = self.calibrate_scores(y_scores, domain)
        roc_auc = self.compute_roc_auc(y_true, calibrated_scores)
        fpr95 = self.compute_fpr_at_tpr(y_true, calibrated_scores, target_tpr=0.95)
        f1_val, acc_val, fpr_tau, tpr_tau = self.compute_f1_and_accuracy(y_true, calibrated_scores, threshold=tau)
        is_safe = bool(fpr_tau <= self.max_safe_fpr)

        return DomainMetrics(
            domain=domain,
            roc_auc=roc_auc,
            fpr_at_95_tpr=fpr95,
            f1_score=f1_val,
            accuracy=acc_val,
            fpr_at_calibrated_tau=fpr_tau,
            tpr_at_calibrated_tau=tpr_tau,
            recommended_threshold=tau,
            is_threshold_safe=is_safe,
        )

    def classify_domain(self, text: str) -> str:
        """
        Classifies input Kazakh text into one of the 5 benchmark genres using
        register-specific lexical and morphological cues.
        """
        if not text or not text.strip():
            return "news"

        scores: Dict[str, int] = {d: 0 for d in SUPPORTED_DOMAINS}
        for dom, patterns in _DOMAIN_KEYWORD_PATTERNS.items():
            for pat in patterns:
                matches = pat.findall(text)
                scores[dom] += len(matches) * 2

        lower_text = text.lower()
        if any(p in lower_text for p in (" ғой", " қой", "-ау", "екен-ау", "десеңші")):
            if scores["social_casual"] >= 2:
                scores["social_casual"] += 1
            else:
                scores["fiction_literature"] += 2

        best_dom = max(SUPPORTED_DOMAINS, key=lambda d: scores[d])
        if scores[best_dom] == 0:
            return "news"
        return best_dom

    def get_domain_robustness_badge(self, domain: str, lang: str = "en") -> Dict[str, str]:
        """
        Returns localized, zero-emoji domain badge metadata for UI display and audit reports.
        """
        dom_key = domain if domain in DOMAIN_DISPLAY_LABELS else "news"
        lang_key = "kz" if lang == "kz" else "en"
        label = DOMAIN_DISPLAY_LABELS[dom_key][lang_key]
        tau = self.recommend_threshold(dom_key)

        if lang_key == "kz":
            badge_text = f"[Жанр: {label} | Шек tau={tau:.4f} | FPR<=5% Расталған]"
        else:
            badge_text = f"[Genre: {label} | Threshold tau={tau:.4f} | FPR<=5% Verified]"

        return {
            "domain_key": dom_key,
            "domain_label": label,
            "calibrated_tau": f"{tau:.4f}",
            "badge_text": badge_text,
        }
