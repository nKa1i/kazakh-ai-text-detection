# -*- coding: utf-8 -*-
"""KazAI-Bench v2 construction, harvesting, and anti-circularity verification package."""

from src.bench.leakage_gate import (
    validate_benchmark_split,
    verify_split_isolation,
)
from src.bench.text_hygiene import (
    compute_normalized_sha256,
    deduplicate_records,
    is_valid_kazakh_text,
    strip_emojis_and_control_chars,
)

__all__ = [
    "compute_normalized_sha256",
    "deduplicate_records",
    "is_valid_kazakh_text",
    "strip_emojis_and_control_chars",
    "validate_benchmark_split",
    "verify_split_isolation",
]
