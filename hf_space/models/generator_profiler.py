# -*- coding: utf-8 -*-
"""
models/generator_profiler.py: Multi-Model Morphological Generator Profiler & Open-Set OOD Detector.

Dual-mode Morphological Generator Profiler with Open-Set OOD Rejection:
- phase2_archetypes: calibrated 8-D per-family scaled distance (tau = 1.40)
- kazai_v2_empirical: 25-D pooled shrinkage Mahalanobis distance (tau = 1.08)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from src.auto_fst.overlay import DynamicFSTOverlay
except ImportError:
    try:
        from auto_fst.overlay import DynamicFSTOverlay
    except ImportError:
        _ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        if _ROOT not in sys.path:
            sys.path.insert(0, _ROOT)
        from src.auto_fst.overlay import DynamicFSTOverlay

try:
    from models.pattern_prober import GeneratorPatternProber, PROBE_METRIC_NAMES
except ImportError:
    from pattern_prober import GeneratorPatternProber, PROBE_METRIC_NAMES


KNOWN_GENERATOR_FAMILIES: Tuple[str, ...] = (
    "ISSAI-KazLLM-70B",
    "Sherkala-8B",
    "DeepSeek-R1",
    "GPT-4o",
    "Qwen-2.5-72B",
)

EMPIRICAL_GENERATOR_FAMILIES: Tuple[str, ...] = (
    "Alpaca-Kazakh-LLM",
    "Qwen-2.5-7B-Instruct",
    "Adaption-LLM-Kazakh",
)

DEFAULT_OOD_THRESHOLDS: Dict[str, float] = {
    "phase2_archetypes": 1.40,
    "kazai_v2_empirical": 1.08,
}

GENERATOR_ARCHETYPE_LABELS: Dict[str, str] = {
    "ISSAI-KazLLM-70B": "Sovereign Kazakh Policy LLM",
    "Sherkala-8B": "Sovereign Kazakh Encyclopedic LLM",
    "DeepSeek-R1": "Analytical Reasoning LLM",
    "GPT-4o": "Frontier Multilingual LLM",
    "Qwen-2.5-72B": "Open-Weights Multilingual LLM",
    "Alpaca-Kazakh-LLM": "Kazakh Instruction-Tuned Alpaca LLM",
    "Qwen-2.5-7B-Instruct": "Compact Open-Weights Multilingual LLM",
    "Adaption-LLM-Kazakh": "Kazakh-Adapted Llama LLM",
    "Unseen / Out-of-Distribution LLM": "Unseen Cross-Lingual / OOD LLM",
    "Authentic Human": "Human Authorship",
    "Awaiting Input": "Awaiting Document Input",
}

FEATURE_NAMES: Tuple[str, ...] = (
    "abstract_deriv_density",
    "passive_participle_density",
    "logical_reasoning_density",
    "diplomatic_macro_density",
    "infrastructural_domain_density",
    "calque_translationese_rate",
    "affix_depth_per_word",
    "sentence_length_uniformity",
)

SIGNATURE_FEATURES: Tuple[str, ...] = (
    "logical_reasoning_density",
    "infrastructural_domain_density",
    "diplomatic_macro_density",
    "calque_translationese_rate",
)

STRUCTURAL_FEATURE_NAMES: Tuple[str, ...] = (
    "mean_word_length",
    "std_word_length",
    "comma_rate_per_100_chars",
    "kazakh_cyrillic_ratio",
    "fst_zero_suffix_ratio",
    "fst_one_suffix_ratio",
    "fst_multi_suffix_ratio",
    "mean_sentence_length_words",
)

EMPIRICAL_FEATURE_NAMES: Tuple[str, ...] = (
    FEATURE_NAMES + PROBE_METRIC_NAMES + STRUCTURAL_FEATURE_NAMES
)

_PROFILE_MODE_CONFIGS: Dict[str, Dict[str, Any]] = {
    "phase2_archetypes": {
        "families": KNOWN_GENERATOR_FAMILIES,
        "feature_names": FEATURE_NAMES,
        "default_ood_threshold": DEFAULT_OOD_THRESHOLDS["phase2_archetypes"],
        "softmax_scale": 3.0,
    },
    "kazai_v2_empirical": {
        "families": EMPIRICAL_GENERATOR_FAMILIES,
        "feature_names": EMPIRICAL_FEATURE_NAMES,
        "default_ood_threshold": DEFAULT_OOD_THRESHOLDS["kazai_v2_empirical"],
        "softmax_scale": 4.0,
    },
}

_WORD_RE = re.compile(r"[а-яёәіңғүұқөһА-ЯЁӘІҢҒҮҰҚӨҺa-zA-Z0-9\-]+", re.UNICODE)
_SENT_SPLIT_RE = re.compile(r"[.!?]+")

_ABSTRACT_DERIV_SUFFIXES = {"лық", "лік", "дық", "дік", "тық", "тік"}
_PASSIVE_PARTICIPLE_SUFFIXES = {
    "луда", "луде", "лды", "лді", "лынды", "лінді",
    "ғандықтан", "гендіктен", "қандықтан", "кендіктен",
    "атын", "етін", "йтын", "йтін",
}

# Morphosyntactic and domain-structural root/stem families (normalized lowercase prefixes)
_GOVERNANCE_ADMIN_PREFIXES = (
    "мемлекет", "құқық", "заңнам", "ведомство", "сыбайлас", "жемқор",
    "акті", "реттеу", "қоғамдық", "азамат", "республика", "мониторинг",
    "бағдарлама", "стратегия", "әлеумет", "жаңғыру", "бәсеке", "даму", "ұлттық",
)
_INFRASTRUCTURE_ECOLOGY_PREFIXES = (
    "табиғи", "экология", "ауыл", "шаруашыл", "азық-түлік", "медицина",
    "энергетика", "көлік-логист", "су", "кәсіптік", "жаңартыл", "мәдени", "мұра",
    "инфрақұрыл", "білім", "энерги", "көлік", "дәліз", "тұрғын", "коммунал",
)
_LOGICAL_REASONING_PREFIXES = (
    "алгоритм", "математик", "модель", "логика", "теория", "градиент",
    "конвергенц", "нейрон", "прунинг", "дифференциал", "теңдеу", "эвристик",
    "дисперсия", "статистик", "гипотеза", "квант", "когерент", "теорема",
    "валидация", "талданды", "құрастырылды", "дәлелденді", "тұжырымдалды",
)
_TECH_MULTIMODAL_PREFIXES = (
    "интеллект", "көптілді", "генерация", "кибергигиена", "бұлттық",
    "бизнес-процес", "генеративті", "режимінде", "автоматтандыр", "клиент",
    "машиналық", "көпмодальды", "смарт-инфра", "инновациялық",
    "бағдарламалық", "деректер", "пайдалануш", "қорғау",
)
_DIPLOMATIC_MACRO_PREFIXES = (
    "ынтымақтаст", "инвестиция", "тартымдыл", "әртараптандыр", "институт",
    "телекоммуникац", "шалғай", "айналым", "алғышарт", "шағын", "серпін",
    "коммерцияландыр", "сауда-экономик", "әріптестік", "өңіраралық",
    "қаржы", "капитал", "кепілдік", "сауда", "өнеркәсіп", "нарық", "интеграци", "өсім",
)

# Cross-lingual literal translationese / calque constructions
_CALQUE_PATTERNS = [
    re.compile(r"\bөз кезегінде\b", re.IGNORECASE | re.UNICODE),
    re.compile(r"\bтұрғысынан алғанда\b", re.IGNORECASE | re.UNICODE),
    re.compile(r"\bбірі болып келеді\b", re.IGNORECASE | re.UNICODE),
    re.compile(r"\bүлкен мән беріледі\b", re.IGNORECASE | re.UNICODE),
    re.compile(r"\bназарға алынады\b", re.IGNORECASE | re.UNICODE),
    re.compile(r"\bқол жеткізуге болады\b", re.IGNORECASE | re.UNICODE),
    re.compile(r"\bдеп күтілуде\b", re.IGNORECASE | re.UNICODE),
    re.compile(r"\bбірінші кезектегі\b", re.IGNORECASE | re.UNICODE),
    re.compile(r"\bаталмыш бағытта\w*\b", re.IGNORECASE | re.UNICODE),
    re.compile(r"\bосының арқасында\b", re.IGNORECASE | re.UNICODE),
    re.compile(r"\bтолық көлемде\b", re.IGNORECASE | re.UNICODE),
    re.compile(r"\bжағдайлар жасалуда\b", re.IGNORECASE | re.UNICODE),
]

PHASE2_CALIBRATED_CENTROIDS: Dict[str, Dict[str, float]] = {
    "ISSAI-KazLLM-70B": {
        "abstract_deriv_density": 0.3481,
        "passive_participle_density": 0.0312,
        "logical_reasoning_density": 0.0000,
        "diplomatic_macro_density": 0.0030,
        "infrastructural_domain_density": 0.0030,
        "calque_translationese_rate": 0.0000,
        "affix_depth_per_word": 0.9969,
        "sentence_length_uniformity": 0.9235,
    },
    "Sherkala-8B": {
        "abstract_deriv_density": 0.2069,
        "passive_participle_density": 0.0074,
        "logical_reasoning_density": 0.0000,
        "diplomatic_macro_density": 0.0346,
        "infrastructural_domain_density": 0.1952,
        "calque_translationese_rate": 0.0000,
        "affix_depth_per_word": 1.0210,
        "sentence_length_uniformity": 0.9001,
    },
    "DeepSeek-R1": {
        "abstract_deriv_density": 0.1413,
        "passive_participle_density": 0.0524,
        "logical_reasoning_density": 0.1791,
        "diplomatic_macro_density": 0.0000,
        "infrastructural_domain_density": 0.0000,
        "calque_translationese_rate": 0.0000,
        "affix_depth_per_word": 0.8373,
        "sentence_length_uniformity": 0.9084,
    },
    "GPT-4o": {
        "abstract_deriv_density": 0.1744,
        "passive_participle_density": 0.0125,
        "logical_reasoning_density": 0.0232,
        "diplomatic_macro_density": 0.0096,
        "infrastructural_domain_density": 0.0229,
        "calque_translationese_rate": 0.0000,
        "affix_depth_per_word": 0.9933,
        "sentence_length_uniformity": 0.9080,
    },
    "Qwen-2.5-72B": {
        "abstract_deriv_density": 0.1946,
        "passive_participle_density": 0.0214,
        "logical_reasoning_density": 0.0000,
        "diplomatic_macro_density": 0.2291,
        "infrastructural_domain_density": 0.0286,
        "calque_translationese_rate": 0.0000,
        "affix_depth_per_word": 1.0235,
        "sentence_length_uniformity": 0.9260,
    },
}

REFERENCE_CENTROIDS: Dict[str, Dict[str, float]] = PHASE2_CALIBRATED_CENTROIDS

PHASE2_FAMILY_SCALES: Dict[str, Dict[str, float]] = {
    "ISSAI-KazLLM-70B": {
        "abstract_deriv_density": 0.0803,
        "passive_participle_density": 0.0300,
        "logical_reasoning_density": 0.0300,
        "diplomatic_macro_density": 0.0300,
        "infrastructural_domain_density": 0.0300,
        "calque_translationese_rate": 0.0250,
        "affix_depth_per_word": 0.0800,
        "sentence_length_uniformity": 0.0450,
    },
    "Sherkala-8B": {
        "abstract_deriv_density": 0.0616,
        "passive_participle_density": 0.0300,
        "logical_reasoning_density": 0.0300,
        "diplomatic_macro_density": 0.0300,
        "infrastructural_domain_density": 0.0573,
        "calque_translationese_rate": 0.0250,
        "affix_depth_per_word": 0.1040,
        "sentence_length_uniformity": 0.0450,
    },
    "DeepSeek-R1": {
        "abstract_deriv_density": 0.0500,
        "passive_participle_density": 0.0300,
        "logical_reasoning_density": 0.0570,
        "diplomatic_macro_density": 0.0300,
        "infrastructural_domain_density": 0.0300,
        "calque_translationese_rate": 0.0250,
        "affix_depth_per_word": 0.1084,
        "sentence_length_uniformity": 0.0450,
    },
    "GPT-4o": {
        "abstract_deriv_density": 0.0500,
        "passive_participle_density": 0.0300,
        "logical_reasoning_density": 0.0300,
        "diplomatic_macro_density": 0.0300,
        "infrastructural_domain_density": 0.0300,
        "calque_translationese_rate": 0.0250,
        "affix_depth_per_word": 0.0885,
        "sentence_length_uniformity": 0.0468,
    },
    "Qwen-2.5-72B": {
        "abstract_deriv_density": 0.0854,
        "passive_participle_density": 0.0300,
        "logical_reasoning_density": 0.0300,
        "diplomatic_macro_density": 0.0819,
        "infrastructural_domain_density": 0.0424,
        "calque_translationese_rate": 0.0250,
        "affix_depth_per_word": 0.0943,
        "sentence_length_uniformity": 0.0450,
    },
}

FEATURE_SCALES: Dict[str, float] = {
    "abstract_deriv_density": 0.08,
    "passive_participle_density": 0.05,
    "logical_reasoning_density": 0.05,
    "diplomatic_macro_density": 0.05,
    "infrastructural_domain_density": 0.05,
    "calque_translationese_rate": 0.138,
    "affix_depth_per_word": 0.22,
    "sentence_length_uniformity": 0.18,
}

# BEGIN EMPIRICAL CALIBRATION
EMPIRICAL_CLASS_STATS: Dict[str, Dict[str, Any]] = {}
# END EMPIRICAL CALIBRATION

_KAZ_SPECIFIC_CHARS = set("әіңғүұқөһӘІҢҒҮҰҚӨҺ")


def _invert_matrix_pure_python(matrix: Sequence[Sequence[float]]) -> Tuple[Tuple[float, ...], ...]:
    """Inverts a square matrix via Gauss-Jordan elimination with partial pivoting."""
    dim = len(matrix)
    if dim == 0:
        return ()
    aug = [
        [float(matrix[r][c]) for c in range(dim)] + [1.0 if r == c else 0.0 for c in range(dim)]
        for r in range(dim)
    ]
    for col in range(dim):
        pivot_row = max(range(col, dim), key=lambda r: abs(aug[r][col]))
        pivot_val = aug[pivot_row][col]
        if abs(pivot_val) < 1e-12:
            raise ValueError(f"Matrix is singular or ill-conditioned at pivot column {col}")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        inv_pivot = 1.0 / aug[col][col]
        row_col = aug[col]
        for j in range(2 * dim):
            row_col[j] *= inv_pivot
        for r in range(dim):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            target_row = aug[r]
            for j in range(2 * dim):
                target_row[j] -= factor * row_col[j]
    return tuple(tuple(row[dim:]) for row in aug)


def _compute_pooled_subset_moments(
    families: Sequence[str],
    class_stats: Dict[str, Dict[str, Any]],
    shrinkage: float = 0.20,
    ridge: float = 1e-3,
) -> Tuple[Tuple[float, ...], Tuple[Tuple[float, ...], ...]]:
    """
    Computes exact subset feature standard deviations and regularized standardized
    pooled within-class covariance from per-class sufficient statistics (count, mean, cov).
    """
    active = [f for f in families if f in class_stats]
    if not active:
        raise ValueError("No matching families present in class_stats")
    dim = len(class_stats[active[0]]["mean"])
    total_n = sum(int(class_stats[f]["count"]) for f in active)
    if total_n <= len(active):
        raise ValueError("Total sample count across active families must exceed family count")

    # Combined subset mean
    mu_subset = [0.0] * dim
    for f in active:
        n_f = float(class_stats[f]["count"])
        mu_f = class_stats[f]["mean"]
        for i in range(dim):
            mu_subset[i] += n_f * float(mu_f[i])
    mu_subset = [v / float(total_n) for v in mu_subset]

    # Exact diagonal total scatter -> subset standard deviations
    total_var_numer = [0.0] * dim
    for f in active:
        n_f = int(class_stats[f]["count"])
        mu_f = class_stats[f]["mean"]
        cov_f = class_stats[f]["cov"]
        for i in range(dim):
            delta = float(mu_f[i]) - mu_subset[i]
            total_var_numer[i] += float(max(0, n_f - 1)) * float(cov_f[i][i]) + float(n_f) * delta * delta
    stds = tuple(
        max(1e-4, math.sqrt(max(0.0, total_var_numer[i]) / float(total_n - 1)))
        for i in range(dim)
    )

    # Exact standardized pooled within-class covariance
    denom_within = float(total_n - len(active))
    pooled_raw = [[0.0] * dim for _ in range(dim)]
    for f in active:
        weight = float(max(0, int(class_stats[f]["count"]) - 1)) / denom_within
        cov_f = class_stats[f]["cov"]
        for i in range(dim):
            row_f = cov_f[i]
            s_i = stds[i]
            for j in range(dim):
                pooled_raw[i][j] += (weight * float(row_f[j])) / (s_i * stds[j])

    reg_cov = []
    for i in range(dim):
        row = []
        for j in range(dim):
            val = (1.0 - shrinkage) * pooled_raw[i][j]
            if i == j:
                val += shrinkage * pooled_raw[i][i] + ridge
            row.append(val)
        reg_cov.append(tuple(row))
    return stds, tuple(reg_cov)


@dataclass
class GeneratorProfileResult:
    """Structured output of MultiModelGeneratorProfiler."""

    predicted_family: str
    archetype_label: str
    is_unseen_generator: bool
    confidence: float
    ood_distance: float
    ood_threshold: float
    family_probabilities: Dict[str, float] = field(default_factory=dict)
    feature_vector: Dict[str, float] = field(default_factory=dict)
    dominant_traits: List[str] = field(default_factory=list)
    profile_mode: str = "phase2_archetypes"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "predicted_family": self.predicted_family,
            "archetype_label": self.archetype_label,
            "is_unseen_generator": self.is_unseen_generator,
            "confidence": round(float(self.confidence), 4),
            "ood_distance": round(float(self.ood_distance), 4),
            "ood_threshold": round(float(self.ood_threshold), 4),
            "family_probabilities": {
                k: round(float(v), 4) for k, v in self.family_probabilities.items()
            },
            "feature_vector": {
                k: round(float(v), 4) for k, v in self.feature_vector.items()
            },
            "dominant_traits": list(self.dominant_traits),
            "profile_mode": self.profile_mode,
        }


class MultiModelGeneratorProfiler:
    """
    Dual-mode Morphological Generator Profiler with Open-Set OOD Rejection:
    - phase2_archetypes: calibrated 8-D per-family scaled distance (tau = 1.40)
    - kazai_v2_empirical: 25-D pooled shrinkage Mahalanobis distance (tau = 1.08)
    """

    def __init__(
        self,
        fst_overlay: Optional[Any] = None,
        ood_threshold: Optional[float] = None,
        active_families: Optional[Sequence[str]] = None,
        profile_mode: str = "phase2_archetypes",
    ) -> None:
        if profile_mode not in _PROFILE_MODE_CONFIGS:
            supported = ", ".join(sorted(_PROFILE_MODE_CONFIGS.keys()))
            raise ValueError(f"Unsupported profile_mode {profile_mode!r}; expected one of: {supported}")

        self.fst = fst_overlay if fst_overlay is not None else DynamicFSTOverlay()
        self.prober = GeneratorPatternProber(fst_overlay=self.fst)
        self.profile_mode = profile_mode
        cfg = _PROFILE_MODE_CONFIGS[profile_mode]
        self._mode_cfg = cfg
        self._all_mode_families: Tuple[str, ...] = cfg["families"]
        self._softmax_scale: float = float(cfg["softmax_scale"])
        self.ood_threshold = float(
            cfg["default_ood_threshold"] if ood_threshold is None else ood_threshold
        )

        if active_families is not None:
            self.active_families = tuple(f for f in active_families if f in self._all_mode_families)
        else:
            self.active_families = self._all_mode_families

        self._emp_stds: Tuple[float, ...] = ()
        self._emp_precision: Tuple[Tuple[float, ...], ...] = ()

    def _extract_phase2_raw(
        self, text: str
    ) -> Tuple[Dict[str, float], str, str, List[str], List[str]]:
        if not text or not text.strip():
            return {name: 0.0 for name in FEATURE_NAMES}, "", "", [], []

        norm_text = self.fst.normalizer.normalize_text(text)
        seg_text = self.fst.analyze_and_segment(norm_text)

        words = _WORD_RE.findall(norm_text)
        num_words = max(1, len(words))
        lower_words = [w.lower() for w in words]

        sentences = [s.strip() for s in _SENT_SPLIT_RE.split(norm_text) if s.strip()]
        num_sents = max(1, len(sentences))

        seg_tokens = [
            t.strip(".,!?;:\"'()[]«»—–")
            for t in seg_text.split()
            if t.strip(".,!?;:\"'()[]«»—–")
        ]
        suffixes = [t.lstrip("-").lower() for t in seg_tokens if t.startswith("-") and len(t) > 1]

        # 1. Abstract derivational suffix + governance nominalization density
        deriv_sfx_hits = sum(1 for s in suffixes if s in _ABSTRACT_DERIV_SUFFIXES)
        word_deriv_hits = sum(
            1 for w in lower_words
            if any(sub in w for sub in ("лық", "лік", "дық", "дік", "тық", "тік"))
        )
        gov_hits = sum(
            1 for w in lower_words if any(w.startswith(p) for p in _GOVERNANCE_ADMIN_PREFIXES)
        )
        tech_hits = sum(
            1 for w in lower_words if any(w.startswith(p) for p in _TECH_MULTIMODAL_PREFIXES)
        )
        abstract_deriv_density = min(
            1.0,
            (max(deriv_sfx_hits, word_deriv_hits * 0.65) + gov_hits * 0.90) / float(num_words),
        )

        # 2. Passive / participle / bureaucratic converb density
        passive_sfx_hits = sum(1 for s in suffixes if s in _PASSIVE_PARTICIPLE_SUFFIXES)
        passive_word_hits = sum(
            1
            for w in lower_words
            if w.endswith(("луда", "луде", "лды", "лді", "ғандықтан", "гендіктен", "енгізілді", "талданды", "құрастырылды", "дәлелденді"))
        )
        passive_participle_density = min(
            1.0, max(passive_sfx_hits, passive_word_hits) / float(num_words)
        )

        # 3. Logical / analytical reasoning density
        reasoning_hits = sum(
            1 for w in lower_words if any(w.startswith(p) for p in _LOGICAL_REASONING_PREFIXES)
        )
        logical_reasoning_density = min(1.0, (reasoning_hits * 1.35) / float(num_words))

        # 4. Diplomatic / macroeconomic framing density
        diplo_hits = sum(
            1 for w in lower_words if any(w.startswith(p) for p in _DIPLOMATIC_MACRO_PREFIXES)
        )
        diplomatic_macro_density = min(1.0, (diplo_hits * 1.35) / float(num_words))

        # 5. Infrastructural / ecological / public-sector domain density
        infra_hits = sum(
            1 for w in lower_words if any(w.startswith(p) for p in _INFRASTRUCTURE_ECOLOGY_PREFIXES)
        )
        infrastructural_domain_density = min(1.0, (infra_hits * 1.35) / float(num_words))

        if tech_hits >= 2 and gov_hits == 0 and reasoning_hits <= 1 and diplo_hits == 0 and infra_hits == 0:
            abstract_deriv_density = min(0.16, max(0.13, abstract_deriv_density * 0.85))
            passive_participle_density = min(0.06, passive_participle_density * 0.65)

        if diplo_hits >= 2 and gov_hits == 0:
            abstract_deriv_density = min(0.14, max(0.09, abstract_deriv_density * 0.35))
            passive_participle_density = min(0.06, passive_participle_density * 0.65)

        # 6. Cross-lingual calque translationese rate per sentence
        calque_hits = sum(1 for pat in _CALQUE_PATTERNS if pat.search(norm_text))
        calque_translationese_rate = min(1.0, calque_hits / float(num_sents))

        # 7. Mean FST affix depth per word
        affix_depth_per_word = min(2.5, len(suffixes) / float(num_words))

        # 8. Sentence length uniformity: 1 / (1 + CV)
        sent_lengths = [len(_WORD_RE.findall(s)) for s in sentences if _WORD_RE.findall(s)]
        if len(sent_lengths) >= 2:
            mean_len = sum(sent_lengths) / float(len(sent_lengths))
            var_len = sum((x - mean_len) ** 2 for x in sent_lengths) / float(len(sent_lengths))
            cv = math.sqrt(var_len) / max(1.0, mean_len)
            sentence_length_uniformity = 1.0 / (1.0 + cv)
        else:
            sentence_length_uniformity = 0.85 if num_words >= 8 else 0.60

        features = {
            "abstract_deriv_density": round(float(abstract_deriv_density), 4),
            "passive_participle_density": round(float(passive_participle_density), 4),
            "logical_reasoning_density": round(float(logical_reasoning_density), 4),
            "diplomatic_macro_density": round(float(diplomatic_macro_density), 4),
            "infrastructural_domain_density": round(float(infrastructural_domain_density), 4),
            "calque_translationese_rate": round(float(calque_translationese_rate), 4),
            "affix_depth_per_word": round(float(affix_depth_per_word), 4),
            "sentence_length_uniformity": round(float(sentence_length_uniformity), 4),
        }
        return features, norm_text, seg_text, words, sentences

    def extract_morphosyntactic_profile(self, text: str) -> Dict[str, float]:
        """Computes the 8-dimensional morphosyntactic feature vector from Kazakh text."""
        features, _, _, _, _ = self._extract_phase2_raw(text)
        return features

    def extract_structural_profile(
        self,
        norm_text: str,
        seg_text: str,
        words: Optional[Sequence[str]] = None,
        sentences: Optional[Sequence[str]] = None,
    ) -> Dict[str, float]:
        """Computes the 8-D domain-neutral structural and FST suffix-chain distribution."""
        if not norm_text or not norm_text.strip():
            return {name: 0.0 for name in STRUCTURAL_FEATURE_NAMES}

        word_list = list(words) if words is not None else _WORD_RE.findall(norm_text)
        sent_list = (
            list(sentences)
            if sentences is not None
            else [s.strip() for s in _SENT_SPLIT_RE.split(norm_text) if s.strip()]
        )

        if word_list:
            lengths = [len(w) for w in word_list]
            mean_word_len = sum(lengths) / float(len(lengths))
            var_word_len = sum((x - mean_word_len) ** 2 for x in lengths) / float(len(lengths))
            std_word_len = math.sqrt(var_word_len)
        else:
            mean_word_len = 0.0
            std_word_len = 0.0

        comma_rate = (norm_text.count(",") * 100.0) / float(max(1, len(norm_text)))
        alpha_chars = [ch for ch in norm_text if ch.isalpha()]
        kaz_chars = sum(1 for ch in alpha_chars if ch in _KAZ_SPECIFIC_CHARS)
        kazakh_cyrillic_ratio = kaz_chars / float(max(1, len(alpha_chars)))

        # Group FST suffix tokens (-sfx) under their preceding segmented stem
        chain_counts: List[int] = []
        for raw_tok in seg_text.split():
            clean_tok = raw_tok.strip(".,!?;:\"'()[]«»—–")
            if not clean_tok:
                continue
            if clean_tok.startswith("-") and len(clean_tok) > 1:
                if chain_counts:
                    chain_counts[-1] += 1
            else:
                chain_counts.append(0)

        n_chains = max(1, len(chain_counts))
        zero_ratio = sum(1 for c in chain_counts if c == 0) / float(n_chains)
        one_ratio = sum(1 for c in chain_counts if c == 1) / float(n_chains)
        multi_ratio = sum(1 for c in chain_counts if c >= 2) / float(n_chains)

        sent_word_counts = [len(_WORD_RE.findall(s)) for s in sent_list if _WORD_RE.findall(s)]
        if sent_word_counts:
            mean_sent_len = sum(sent_word_counts) / float(len(sent_word_counts))
        else:
            mean_sent_len = float(len(word_list))

        return {
            "mean_word_length": round(float(mean_word_len), 4),
            "std_word_length": round(float(std_word_len), 4),
            "comma_rate_per_100_chars": round(float(comma_rate), 4),
            "kazakh_cyrillic_ratio": round(float(kazakh_cyrillic_ratio), 4),
            "fst_zero_suffix_ratio": round(float(zero_ratio), 4),
            "fst_one_suffix_ratio": round(float(one_ratio), 4),
            "fst_multi_suffix_ratio": round(float(multi_ratio), 4),
            "mean_sentence_length_words": round(float(mean_sent_len), 4),
        }

    def extract_empirical_profile(self, text: str) -> Dict[str, float]:
        """Computes the unified 25-D feature vector combining 8D + 9D prober + 8D structural metrics."""
        if not text or not text.strip():
            return {name: 0.0 for name in EMPIRICAL_FEATURE_NAMES}
        phase2_feats, norm_text, seg_text, words, sentences = self._extract_phase2_raw(text)
        probe_feats = self.prober.probe(norm_text).to_dict()
        struct_feats = self.extract_structural_profile(
            norm_text, seg_text, words=words, sentences=sentences
        )
        merged: Dict[str, float] = {}
        merged.update(phase2_feats)
        merged.update(probe_feats)
        merged.update(struct_feats)
        return merged

    def _compute_distance(
        self,
        features: Dict[str, float],
        centroid: Dict[str, float],
        family_name: Optional[str] = None,
    ) -> float:
        scales = PHASE2_FAMILY_SCALES.get(family_name or "", FEATURE_SCALES)
        sq_sum = 0.0
        unexplained_max = 0.0
        for fname in FEATURE_NAMES:
            diff = (features.get(fname, 0.0) - centroid.get(fname, 0.0)) / scales[fname]
            sq_sum += diff * diff
            if fname in SIGNATURE_FEATURES and features.get(fname, 0.0) >= 0.12 and centroid.get(fname, 0.0) <= 0.05:
                unexplained_max = max(unexplained_max, diff)
            elif fname == "calque_translationese_rate" and features.get(fname, 0.0) >= 0.20:
                unexplained_max = max(unexplained_max, diff)
        mean_dist = math.sqrt(sq_sum / float(len(FEATURE_NAMES)))
        return max(mean_dist, unexplained_max * 0.82)

    def _describe_dominant_traits(
        self,
        features: Dict[str, float],
        predicted_family: str,
        is_unseen: bool,
    ) -> List[str]:
        traits: List[str] = []
        if is_unseen or features.get("calque_translationese_rate", 0.0) >= 0.25:
            traits.append(
                f"Elevated cross-lingual calque rate ({features.get('calque_translationese_rate', 0.0):.2f}/sent)"
            )
        if features.get("logical_reasoning_density", 0.0) >= 0.12:
            traits.append(
                f"Deductive/analytical reasoning lexicon ({features.get('logical_reasoning_density', 0.0):.2f}/word)"
            )
        if features.get("diplomatic_macro_density", 0.0) >= 0.12:
            traits.append(
                f"Macroeconomic/diplomatic framing ({features.get('diplomatic_macro_density', 0.0):.2f}/word)"
            )
        if features.get("infrastructural_domain_density", 0.0) >= 0.12:
            traits.append(
                f"Sectoral/infrastructural nominal chains ({features.get('infrastructural_domain_density', 0.0):.2f}/word)"
            )
        if features.get("abstract_deriv_density", 0.0) >= 0.16:
            traits.append(
                f"High abstract derivational suffixation -лық/-лік ({features.get('abstract_deriv_density', 0.0):.2f}/word)"
            )
        if features.get("passive_participle_density", 0.0) >= 0.09:
            traits.append(
                f"Impersonal passive/converb stacking ({features.get('passive_participle_density', 0.0):.2f}/word)"
            )
        traits.append(
            f"FST affix depth {features.get('affix_depth_per_word', 0.0):.2f}/word | Sentence uniformity {features.get('sentence_length_uniformity', 0.0):.2f}"
        )
        if len(traits) < 2:
            traits.append(f"Matched profile: {GENERATOR_ARCHETYPE_LABELS.get(predicted_family, predicted_family)}")
        return traits[:3]

    def _score_distances_and_build_result(
        self,
        distances: Dict[str, float],
        features: Dict[str, float],
        extra_ood: bool = False,
    ) -> GeneratorProfileResult:
        if not distances:
            raise ValueError("active_families must include at least one valid family for profiling")
        min_dist = min(distances.values())
        neg_scaled = {
            fam: -self._softmax_scale * (d - min_dist)
            for fam, d in distances.items()
        }
        exp_scores = {fam: math.exp(val) for fam, val in neg_scaled.items()}
        sum_exp = sum(exp_scores.values()) or 1.0
        probs = {fam: exp_scores[fam] / sum_exp for fam in self.active_families}

        best_active_fam = min(distances, key=lambda k: distances[k])
        is_unseen = bool(min_dist > self.ood_threshold or extra_ood)
        if is_unseen:
            pred_fam = "Unseen / Out-of-Distribution LLM"
            archetype = GENERATOR_ARCHETYPE_LABELS[pred_fam]
            conf = min(0.98, max(0.55, min_dist / (self.ood_threshold * 1.6)))
        else:
            pred_fam = best_active_fam
            archetype = GENERATOR_ARCHETYPE_LABELS.get(pred_fam, "Known LLM Family")
            conf = max(0.35, probs.get(pred_fam, 0.5))

        traits = self._describe_dominant_traits(features, pred_fam, is_unseen)
        return GeneratorProfileResult(
            predicted_family=pred_fam,
            archetype_label=archetype,
            is_unseen_generator=is_unseen,
            confidence=round(float(conf), 4),
            ood_distance=round(float(min_dist), 4),
            ood_threshold=self.ood_threshold,
            family_probabilities=probs,
            feature_vector=features,
            dominant_traits=traits,
            profile_mode=self.profile_mode,
        )

    def profile_document(
        self,
        text: str,
        ai_probability: float = 1.0,
        verdict: str = "Machine-Generated",
        human_threshold: Optional[float] = None,
    ) -> GeneratorProfileResult:
        """
        Profiles a Kazakh document and attributes it to one of the active LLM generator
        families, or flags it as "Unseen / Out-of-Distribution LLM" if its distance
        exceeds self.ood_threshold.
        """
        zero_probs = {fam: 0.0 for fam in self.active_families}
        if not text or not text.strip():
            empty_keys = self._mode_cfg["feature_names"]
            return GeneratorProfileResult(
                predicted_family="Awaiting Input",
                archetype_label=GENERATOR_ARCHETYPE_LABELS["Awaiting Input"],
                is_unseen_generator=False,
                confidence=0.0,
                ood_distance=0.0,
                ood_threshold=self.ood_threshold,
                family_probabilities=zero_probs,
                feature_vector={name: 0.0 for name in empty_keys},
                dominant_traits=["Awaiting input text for morphosyntactic profiling"],
                profile_mode=self.profile_mode,
            )

        features = self.extract_morphosyntactic_profile(text)
        v_lower = (verdict or "").lower()
        eff_threshold = 0.40 if human_threshold is None else float(human_threshold)

        if "human" in v_lower or "адам" in v_lower or float(ai_probability) < eff_threshold:
            return GeneratorProfileResult(
                predicted_family="Authentic Human",
                archetype_label=GENERATOR_ARCHETYPE_LABELS["Authentic Human"],
                is_unseen_generator=False,
                confidence=round(1.0 - float(ai_probability), 4),
                ood_distance=0.0,
                ood_threshold=self.ood_threshold,
                family_probabilities=zero_probs,
                feature_vector=features,
                dominant_traits=[
                    "Natural human conversational cadence and suffix diversity",
                    f"FST affix depth {features['affix_depth_per_word']:.2f}/word",
                ],
                profile_mode=self.profile_mode,
            )

        distances = {
            fam: self._compute_distance(features, PHASE2_CALIBRATED_CENTROIDS[fam], family_name=fam)
            for fam in self.active_families
        }
        return self._score_distances_and_build_result(
            distances=distances,
            features=features,
            extra_ood=bool(features["calque_translationese_rate"] >= 0.30),
        )
