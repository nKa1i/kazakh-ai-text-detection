# -*- coding: utf-8 -*-
"""KazAI-Bench v2 construction, harvesting, and anti-circularity verification package."""

from src.bench.human_harvester import harvest_human_corpora
from src.bench.leakage_gate import (
    validate_benchmark_split,
    verify_split_isolation,
)
from src.bench.multi_llm_builder import (
    assemble_non_template_ai_pool,
    build_neutral_genre_prompt,
    generate_kaggle_t4_kernel_files,
)
from src.bench.text_hygiene import (
    compute_normalized_sha256,
    deduplicate_records,
    fetch_cached_range_file,
    is_valid_kazakh_text,
    strip_emojis_and_control_chars,
)

__all__ = [
    "assemble_non_template_ai_pool",
    "build_neutral_genre_prompt",
    "compute_normalized_sha256",
    "deduplicate_records",
    "fetch_cached_range_file",
    "generate_kaggle_t4_kernel_files",
    "harvest_human_corpora",
    "is_valid_kazakh_text",
    "strip_emojis_and_control_chars",
    "validate_benchmark_split",
    "verify_split_isolation",
]
