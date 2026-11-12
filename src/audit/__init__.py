# -*- coding: utf-8 -*-
"""Empirical Claims & Reproducibility Audit package for the dissertation."""

from src.audit.artifact_verifier import (
    audit_dataset_files,
    audit_lexicon_promotions,
    compute_marker_leakage,
    inspect_model_artifacts,
)
from src.audit.latex_claim_extractor import (
    audit_scalar_claims,
    classify_thesis_tables,
    extract_latex_tables,
)

__all__ = [
    "audit_dataset_files",
    "audit_lexicon_promotions",
    "audit_scalar_claims",
    "classify_thesis_tables",
    "compute_marker_leakage",
    "extract_latex_tables",
    "inspect_model_artifacts",
]
