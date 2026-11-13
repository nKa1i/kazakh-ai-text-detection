# -*- coding: utf-8 -*-
"""
src/bench/leakage_gate.py: Cryptographic SHA-256 split isolation and anti-circularity
regex marker leakage validator for KazAI-Bench v2.
"""

from typing import Any, Dict, List

from src.audit.artifact_verifier import compute_marker_leakage
from src.bench.text_hygiene import compute_normalized_sha256


def verify_split_isolation(
    split_a: List[Dict[str, Any]],
    split_b: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Verifies zero normalized SHA-256 text overlap between two dataset splits."""
    hashes_a = {
        compute_normalized_sha256(r["text"])
        for r in split_a
        if isinstance(r, dict) and isinstance(r.get("text"), str) and r["text"].strip()
    }
    hashes_b = {
        compute_normalized_sha256(r["text"])
        for r in split_b
        if isinstance(r, dict) and isinstance(r.get("text"), str) and r["text"].strip()
    }
    overlap = hashes_a.intersection(hashes_b)
    return {
        "split_a_unique_hashes": len(hashes_a),
        "split_b_unique_hashes": len(hashes_b),
        "overlap_count": len(overlap),
        "is_isolated": len(overlap) == 0,
    }


def validate_benchmark_split(
    records: List[Dict[str, Any]],
    max_ai_marker_rate: float = 0.25,
    min_4gram_ratio: float = 0.65,
) -> Dict[str, Any]:
    """
    Runs internal duplication, marker leakage, and 4-gram diversity checks on a split.
    Passes only if duplicate_rate == 0.0, ai_text_ai_marker_hit_rate <= max_ai_marker_rate,
    unique_4gram_ratio >= min_4gram_ratio, and is_circular_or_template is False.
    """
    texts = [
        r["text"]
        for r in records
        if isinstance(r, dict) and isinstance(r.get("text"), str) and r["text"].strip()
    ]
    hashes = [compute_normalized_sha256(t) for t in texts]
    unique_count = len(set(hashes))
    duplicate_rate = round(1.0 - (unique_count / len(hashes)), 4) if hashes else 0.0

    leakage = compute_marker_leakage(records)
    passed = (
        len(records) > 0
        and unique_count > 0
        and len(texts) == len(records)
        and duplicate_rate == 0.0
        and leakage["ai_text_ai_marker_hit_rate"] <= max_ai_marker_rate
        and leakage["unique_4gram_ratio"] >= min_4gram_ratio
        and not leakage["is_circular_or_template"]
    )

    return {
        "passed": passed,
        "total_records": len(records),
        "unique_records": unique_count,
        "duplicate_rate": duplicate_rate,
        **leakage,
    }
