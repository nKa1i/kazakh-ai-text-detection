# -*- coding: utf-8 -*-
"""
models/stylometric_features.py: Deterministic 24-D pure-Python/NumPy stylometric,
orthographic, and Auto-FST v2 morphosyntactic feature extractor for Kazakh AI detection.
Zero torch or transformers dependencies; shared cleanly with hf_space/.
"""

from __future__ import annotations

import math
import os
import re
import sys
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

try:
    from models.pattern_prober import PROBE_METRIC_NAMES, GeneratorPatternProber
except ImportError:
    try:
        from pattern_prober import PROBE_METRIC_NAMES, GeneratorPatternProber
    except ImportError:
        try:
            from .pattern_prober import PROBE_METRIC_NAMES, GeneratorPatternProber
        except ImportError:
            _ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
            if _ROOT not in sys.path:
                sys.path.insert(0, _ROOT)
            from models.pattern_prober import PROBE_METRIC_NAMES, GeneratorPatternProber

_WORD_RE = re.compile(r"[а-яёәіңғүұқөһА-ЯЁӘІҢҒҮҰҚӨҺa-zA-Z0-9\-]+", re.UNICODE)
_SENT_SPLIT_RE = re.compile(r"[.!?]+", re.UNICODE)
_KAZAKH_EXT_CHARS = set("әіңғүұқөһӘІҢҒҮҰҚӨҺ")
_LATIN_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")

STYLOMETRIC_FEATURE_NAMES: Tuple[str, ...] = tuple(PROBE_METRIC_NAMES) + (
    "mean_word_len",
    "std_word_len",
    "long_word_ratio_10plus",
    "sent_len_mean",
    "sent_len_std",
    "comma_rate_per_word",
    "colon_dash_rate_per_word",
    "quote_rate_per_word",
    "quest_excl_rate_per_word",
    "uppercase_ratio",
    "digit_ratio",
    "kazakh_ext_cyrillic_ratio",
    "latin_char_ratio",
    "fst_known_or_loan_ratio",
    "log_word_count",
)
STYLOMETRIC_FEATURE_DIM: int = len(STYLOMETRIC_FEATURE_NAMES)


def extract_stylometric_vector(
    text: str,
    prober: Optional[GeneratorPatternProber] = None,
    fst_overlay: Optional[Any] = None,
) -> np.ndarray:
    """Extracts a deterministic 24-D float32 feature vector for one Kazakh text chunk."""
    vec = np.zeros(STYLOMETRIC_FEATURE_DIM, dtype=np.float32)
    raw = str(text or "").strip()
    if not raw:
        return vec

    active_prober = prober if prober is not None else GeneratorPatternProber(fst_overlay=fst_overlay)
    probe_res = active_prober.probe(raw)

    idx = 0
    for name in PROBE_METRIC_NAMES:
        val = float(getattr(probe_res, name, 0.0))
        vec[idx] = val if math.isfinite(val) else 0.0
        idx += 1

    words = _WORD_RE.findall(raw)
    n_words = max(1, len(words))
    word_lens = np.array([len(w) for w in words], dtype=np.float32) if words else np.zeros(1, dtype=np.float32)
    mean_wl = float(np.mean(word_lens)) if words else 0.0
    std_wl = float(np.std(word_lens)) if words else 0.0
    long_wl_ratio = float(sum(1 for w in words if len(w) >= 10) / n_words) if words else 0.0

    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(raw) if s.strip()]
    sent_w_counts = [len(_WORD_RE.findall(s)) for s in sentences] or ([len(words)] if words else [0])
    sent_mean = float(np.mean(sent_w_counts))
    sent_std = float(np.std(sent_w_counts))

    comma_rate = float(raw.count(",") / n_words)
    colon_dash_rate = float((raw.count(":") + raw.count("—") + raw.count("-")) / n_words)
    quote_rate = float((raw.count('"') + raw.count("«") + raw.count("»")) / n_words)
    quest_excl_rate = float((raw.count("?") + raw.count("!")) / n_words)

    chars = [c for c in raw if not c.isspace()]
    n_chars = max(1, len(chars))
    upper_ratio = float(sum(1 for c in chars if c.isupper()) / n_chars)
    digit_ratio = float(sum(1 for c in chars if c.isdigit()) / n_chars)
    kaz_ext_ratio = float(sum(1 for c in chars if c in _KAZAKH_EXT_CHARS) / n_chars)
    latin_ratio = float(sum(1 for c in chars if c in _LATIN_CHARS) / n_chars)

    fst_hits = 0
    fst_obj = fst_overlay if fst_overlay is not None else getattr(active_prober, "fst", None)
    if fst_obj is not None and words:
        custom_roots = (
            getattr(fst_obj, "custom_lexicon", None)
            or getattr(fst_obj, "discovered_roots", None)
            or getattr(fst_obj, "roots", None)
            or {}
        )
        loan_roots = getattr(fst_obj, "loanword_roots", None) or ()
        for w in words:
            try:
                norm_w = w.lower()
                hit = False

                # 1. Custom / discovered roots from live FST overlay
                if custom_roots:
                    if norm_w in custom_roots or any(
                        norm_w.startswith(r) and len(norm_w) >= len(r) for r in custom_roots
                    ):
                        hit = True

                # 2. _segment_loanword decomposition
                if not hit and hasattr(fst_obj, "_segment_loanword"):
                    if fst_obj._segment_loanword(norm_w) is not None:
                        hit = True

                # 3. analyze_word if present
                if not hit and hasattr(fst_obj, "analyze_word"):
                    decomp = fst_obj.analyze_word(norm_w)
                    if isinstance(decomp, dict) and (
                        decomp.get("root") in custom_roots
                        or decomp.get("is_loanword")
                        or len(decomp.get("affixes") or decomp.get("suffixes") or ()) > 0
                    ):
                        hit = True

                # 4. Known common loanword roots
                if not hit and loan_roots:
                    if any(norm_w.startswith(r) and len(norm_w) >= len(r) for r in loan_roots):
                        hit = True

                if hit:
                    fst_hits += 1
            except Exception:
                continue
    fst_ratio = float(fst_hits / n_words) if words else 0.0
    log_wc = float(math.log1p(len(words)))

    extra = (
        mean_wl,
        std_wl,
        long_wl_ratio,
        sent_mean,
        sent_std,
        comma_rate,
        colon_dash_rate,
        quote_rate,
        quest_excl_rate,
        upper_ratio,
        digit_ratio,
        kaz_ext_ratio,
        latin_ratio,
        fst_ratio,
        log_wc,
    )
    for j, val in enumerate(extra):
        vec[idx + j] = val if math.isfinite(val) else 0.0
    return vec


def extract_stylometric_matrix(
    texts: Sequence[str],
    fst_overlay: Optional[Any] = None,
    mean: Optional[Sequence[float]] = None,
    std: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Extracts [B, 24] float32 feature matrix and applies optional z-score standardization."""
    n = len(texts)
    if n == 0:
        return np.zeros((0, STYLOMETRIC_FEATURE_DIM), dtype=np.float32)

    prober = GeneratorPatternProber(fst_overlay=fst_overlay)
    mat = np.vstack([extract_stylometric_vector(t, prober=prober, fst_overlay=fst_overlay) for t in texts]).astype(np.float32)

    if mean is not None and len(mean) == STYLOMETRIC_FEATURE_DIM:
        m_arr = np.asarray(mean, dtype=np.float32).reshape(1, STYLOMETRIC_FEATURE_DIM)
        mat = mat - m_arr
    if std is not None and len(std) == STYLOMETRIC_FEATURE_DIM:
        s_arr = np.maximum(np.asarray(std, dtype=np.float32).reshape(1, STYLOMETRIC_FEATURE_DIM), 1e-4)
        mat = mat / s_arr
        mat = np.clip(mat, -8.0, 8.0)

    return np.ascontiguousarray(mat, dtype=np.float32)


def fit_stylometric_scaler(
    texts: Sequence[str],
    fst_overlay: Optional[Any] = None,
) -> Tuple[List[float], List[float]]:
    """Fits per-feature mean and floor-guarded std strictly on training texts."""
    mat = extract_stylometric_matrix(texts, fst_overlay=fst_overlay)
    if len(mat) == 0:
        return [0.0] * STYLOMETRIC_FEATURE_DIM, [1.0] * STYLOMETRIC_FEATURE_DIM
    mean = np.mean(mat, axis=0, dtype=np.float64)
    std = np.maximum(np.std(mat, axis=0, dtype=np.float64), 1e-4)
    return [float(x) for x in mean.tolist()], [max(float(x), 1e-4) for x in std.tolist()]
