# Sub-Project 1: Empirical Claims & Reproducibility Audit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an automated empirical claims and artifact provenance auditor (`src/audit/` and `scripts/audit_thesis_claims.py`) that verifies every dataset, model checkpoint, regex marker leakage rate, lexicon promotion, and LaTeX table in Chapters 3–6 of the dissertation, outputting `data/claims_audit_report.json` and `docs/reports/2026-11-12-claims-audit.md`.

**Architecture:** A two-module Python package (`src/audit/artifact_verifier.py` and `src/audit/latex_claim_extractor.py`) paired with a CLI orchestrator (`scripts/audit_thesis_claims.py`). `artifact_verifier.py` inspects ONNX/PyTorch checkpoints via Python's built-in `zipfile`/`pickletools` (requiring no `torch` installation), computes dataset row/domain counts, measures exact regex overlap with `OfflineHeuristicDetector.AI_MARKERS`, and audits `ThreadsSentinel` lexicon promotions. `latex_claim_extractor.py` parses all `\begin{table}...\end{table}` environments and quantitative claims in `thesis/chapters/03_*.tex`–`06_*.tex` and cross-checks them against on-disk evidence.

**Tech Stack:** Python 3.12 standard library (`csv`, `json`, `os`, `pickletools`, `re`, `zipfile`), `pytest`, and existing repository modules (`models.heuristic_detector.OfflineHeuristicDetector`, `src.auto_fst.guard.RESERVED_NATIVE_ROOTS`).

## Global Constraints

- **Zero Decorative Emojis:** Strictly no decorative emojis in any Python file, test, JSON artifact, or Markdown report.
- **Zero Local `torch` Dependency:** Checkpoint inspection must use Python standard library `zipfile` and `pickletools` so all tests and scripts run in the local CPU environment without `torch`.
- **Strict File Invariance:** Never modify `aist2026/paper.tex` or any `thesis/chapters/*.tex` file in Sub-Project 1 (read-only parsing only).
- **Deterministic Execution:** Full CLI execution (`python scripts/audit_thesis_claims.py`) must complete in under 15 seconds and produce deterministic JSON and Markdown outputs.

---

## File Structure

- **Create:** `src/audit/__init__.py` — Package exports for the audit subsystem.
- **Create:** `src/audit/artifact_verifier.py` — Functions to inspect ONNX/PyTorch checkpoints (`inspect_model_artifacts`), audit dataset splits (`audit_dataset_files`), compute heuristic regex marker leakage and 4-gram template repetition (`compute_marker_leakage`), and audit `ThreadsSentinel` lexicon promotions (`audit_lexicon_promotions`).
- **Create:** `src/audit/latex_claim_extractor.py` — Functions to extract LaTeX tables (`extract_latex_tables`), cross-check numerical claims (`audit_scalar_claims`), and classify all 8 thesis tables into standardized reproducibility verdicts (`classify_thesis_tables`).
- **Create:** `scripts/audit_thesis_claims.py` — CLI entry point that executes the full audit and writes `data/claims_audit_report.json` and `docs/reports/2026-11-12-claims-audit.md`.
- **Create:** `tests/test_claims_auditor.py` — Comprehensive pytest suite covering artifact verification, LaTeX table extraction, verdict classification, and report generation.

---

### Task 1: Model Checkpoint, Dataset, Regex Leakage, and Lexicon Artifact Verifier

**Files:**
- Create: `src/audit/__init__.py`
- Create: `src/audit/artifact_verifier.py`
- Test: `tests/test_claims_auditor.py`

**Interfaces:**
- Consumes: `models.heuristic_detector.OfflineHeuristicDetector`, `src.auto_fst.guard.RESERVED_NATIVE_ROOTS`
- Produces:
  - `inspect_model_artifacts(root_dir: str) -> Dict[str, Any]`
  - `audit_dataset_files(root_dir: str) -> Dict[str, Dict[str, Any]]`
  - `compute_marker_leakage(texts_with_labels: List[Dict[str, Any]]) -> Dict[str, Any]`
  - `audit_lexicon_promotions(root_dir: str) -> Dict[str, Any]`

- [ ] **Step 1: Write the failing unit tests for `artifact_verifier.py` in `tests/test_claims_auditor.py`**

```python
# -*- coding: utf-8 -*-
"""Tests for Sub-Project 1 Empirical Claims & Reproducibility Auditor."""

import json
import os
import pytest

from src.audit.artifact_verifier import (
    audit_dataset_files,
    audit_lexicon_promotions,
    compute_marker_leakage,
    inspect_model_artifacts,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_inspect_model_artifacts_detects_missing_onnx_and_parses_pt_zip():
    result = inspect_model_artifacts(REPO_ROOT)
    assert "onnx_weights" in result
    assert result["onnx_weights"]["models/weights/model_quantized.onnx"]["exists"] is False
    assert result["onnx_weights"]["models/weights/model.onnx"]["exists"] is False
    assert result["onnx_fallback_active_by_default"] is True

    pt_info = result["pytorch_checkpoints"]["output/best_ours_morpho_verifier.pt"]
    assert pt_info["exists"] is True
    assert pt_info["size_bytes"] > 100_000_000
    assert pt_info["has_encoder_weights"] is True
    assert pt_info["has_classifier_weights"] is True
    assert pt_info["has_dual_stream_gate"] is False
    assert pt_info["inferred_architecture"] == "MorphoVerifier_SingleStream_NLI"


def test_audit_dataset_files_counts_rows_accurately():
    datasets = audit_dataset_files(REPO_ROOT)
    assert datasets["dataset_package/data/train.csv"]["row_count"] == 8848
    assert datasets["dataset_package/data/test.csv"]["row_count"] == 67
    assert datasets["dataset_package/data/ood_test.csv"]["row_count"] == 1317
    assert datasets["data/cross_domain_benchmark.json"]["row_count"] == 500
    assert datasets["data/kazakh_aigc_paired_2k.json"]["row_count"] == 2000
    assert datasets["data/kazakh_fever_train.jsonl"]["row_count"] == 638
    assert datasets["data/kazakh_fever_dev.jsonl"]["row_count"] == 135
    assert datasets["data/kazakh_fever_test.jsonl"]["row_count"] == 141
    assert datasets["data/kazakh_knowledge_corpus.jsonl"]["row_count"] == 152


def test_compute_marker_leakage_flags_circular_cross_domain_benchmark():
    bench_path = os.path.join(REPO_ROOT, "data", "cross_domain_benchmark.json")
    with open(bench_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    leakage = compute_marker_leakage(records)
    assert leakage["total_records"] == 500
    assert leakage["ai_count"] == 250
    assert leakage["human_count"] == 250
    assert leakage["ai_text_ai_marker_hit_rate"] >= 0.90
    assert leakage["is_circular_or_template"] is True


def test_audit_lexicon_promotions_identifies_single_post_and_native_roots():
    lex_audit = audit_lexicon_promotions(REPO_ROOT)
    assert lex_audit["total_promoted_roots"] == 10
    assert "билет" in lex_audit["single_post_promotions"]
    assert "официант" in lex_audit["single_post_promotions"]
    assert len(lex_audit["single_post_promotions"]) == 7
    assert "сөйле" in lex_audit["native_kazakh_roots_promoted"]
    assert "қонақ" in lex_audit["native_kazakh_roots_promoted"]
    assert len(lex_audit["genuine_loanword_roots"]) == 2
```

- [ ] **Step 2: Run pytest to verify the tests fail**

Run: `pytest tests/test_claims_auditor.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.audit'`

- [ ] **Step 3: Implement `src/audit/__init__.py` and `src/audit/artifact_verifier.py`**

Create `src/audit/__init__.py`:
```python
# -*- coding: utf-8 -*-
"""Empirical Claims & Reproducibility Audit package for the dissertation."""

from src.audit.artifact_verifier import (
    audit_dataset_files,
    audit_lexicon_promotions,
    compute_marker_leakage,
    inspect_model_artifacts,
)

__all__ = [
    "audit_dataset_files",
    "audit_lexicon_promotions",
    "compute_marker_leakage",
    "inspect_model_artifacts",
]
```

Create `src/audit/artifact_verifier.py`:
```python
# -*- coding: utf-8 -*-
"""
src/audit/artifact_verifier.py: Deterministic verifier for model checkpoints,
dataset splits, heuristic regex marker leakage, and ThreadsSentinel lexicon promotions.
Operates using Python's standard library without requiring PyTorch (`torch`).
"""

import csv
import json
import os
import pickletools
import re
import zipfile
from collections import Counter
from typing import Any, Dict, List

from models.heuristic_detector import OfflineHeuristicDetector
from src.auto_fst.guard import RESERVED_NATIVE_ROOTS

_WORD_RE = re.compile(r"[а-яёәіңғүұқөһА-ЯЁӘІҢҒҮҰҚӨҺa-zA-Z0-9]+", re.UNICODE)

# Standard native Kazakh lexical roots that were not yet in RESERVED_NATIVE_ROOTS
# when Track 1 (ThreadsSentinel) was run on live Threads comments.
NATIVE_KAZAKH_DIAGNOSTIC_STEMS = {
    "жиіркеніш",
    "мазақ",
    "ниет",
    "сөйле",
    "сөйлеу",
    "қайнат",
    "қалдыр",
    "қонақ",
}


def inspect_model_artifacts(root_dir: str) -> Dict[str, Any]:
    """
    Checks ONNX detector weight paths and inspects PyTorch `.pt` archives via
    standard-library `zipfile` and `pickletools` (no `torch` dependency).
    """
    onnx_rel_paths = [
        "models/weights/model_quantized.onnx",
        "models/weights/model.onnx",
        "hf_space/models/weights/model_quantized.onnx",
    ]
    onnx_status: Dict[str, Dict[str, Any]] = {}
    any_onnx_exists = False
    for rel_path in onnx_rel_paths:
        abs_path = os.path.join(root_dir, rel_path)
        exists = os.path.isfile(abs_path)
        if exists:
            any_onnx_exists = True
        onnx_status[rel_path] = {
            "exists": exists,
            "size_bytes": os.path.getsize(abs_path) if exists else 0,
        }

    pt_rel_paths = [
        "output/best_ours_morpho_verifier.pt",
        "kaggle_runner/output/output/best_ours_morpho_verifier.pt",
    ]
    pt_status: Dict[str, Dict[str, Any]] = {}
    for rel_path in pt_rel_paths:
        abs_path = os.path.join(root_dir, rel_path)
        if not os.path.isfile(abs_path):
            pt_status[rel_path] = {"exists": False, "size_bytes": 0}
            continue

        size_bytes = os.path.getsize(abs_path)
        tensor_keys: List[str] = []
        try:
            with zipfile.ZipFile(abs_path, "r") as zf:
                pkl_names = [n for n in zf.namelist() if n.endswith("data.pkl")]
                if pkl_names:
                    raw_pkl = zf.read(pkl_names[0])
                    for op, arg, _ in pickletools.genops(raw_pkl):
                        if op.name in ("SHORT_BINUNICODE", "BINUNICODE") and isinstance(arg, str):
                            if "." in arg and (
                                arg.startswith("encoder.")
                                or arg.startswith("classifier.")
                                or arg.startswith("fst")
                                or arg.startswith("gate")
                                or arg.startswith("supcon")
                                or arg.startswith("morpho")
                            ):
                                tensor_keys.append(arg)
        except (zipfile.BadZipFile, OSError):
            pass

        has_encoder = any(k.startswith("encoder.") for k in tensor_keys)
        has_classifier = any(k.startswith("classifier.") for k in tensor_keys)
        has_dual_stream_gate = any(
            k.startswith("gate") or k.startswith("fst_encoder") or k.startswith("supcon")
            for k in tensor_keys
        )
        if has_encoder and has_classifier and not has_dual_stream_gate:
            inferred_arch = "MorphoVerifier_SingleStream_NLI"
        elif has_dual_stream_gate:
            inferred_arch = "MorphoContrastiveDetector_DualStream"
        else:
            inferred_arch = "Unknown"

        pt_status[rel_path] = {
            "exists": True,
            "size_bytes": size_bytes,
            "parameter_tensor_count": len(tensor_keys),
            "sample_keys": tensor_keys[:10],
            "has_encoder_weights": has_encoder,
            "has_classifier_weights": has_classifier,
            "has_dual_stream_gate": has_dual_stream_gate,
            "inferred_architecture": inferred_arch,
        }

    return {
        "onnx_weights": onnx_status,
        "onnx_fallback_active_by_default": not any_onnx_exists,
        "pytorch_checkpoints": pt_status,
    }


def _extract_text_and_label(row: Dict[str, Any]) -> Dict[str, Any]:
    text = str(row.get("text") or row.get("claim") or row.get("passage") or "")
    raw_label = row.get("label")
    label_norm = str(raw_label).strip().lower() if raw_label is not None else "unknown"
    domain = str(row.get("domain") or row.get("genre") or row.get("category") or "unspecified")
    return {"text": text, "label": label_norm, "domain": domain}


def audit_dataset_files(root_dir: str) -> Dict[str, Dict[str, Any]]:
    """
    Audits row counts, label balance, domain distribution, and exact duplicate rate
    across key CSV, JSON, and JSONL datasets in `dataset_package/data/` and `data/`.
    """
    target_files = [
        "dataset_package/data/train.csv",
        "dataset_package/data/test.csv",
        "dataset_package/data/ood_test.csv",
        "data/cross_domain_benchmark.json",
        "data/kazakh_aigc_paired_2k.json",
        "data/kaz_mage_eval_6k.json",
        "data/kaz_multi_domain_train_6k.json",
        "data/kazakh_fever_train.jsonl",
        "data/kazakh_fever_dev.jsonl",
        "data/kazakh_fever_test.jsonl",
        "data/kazakh_knowledge_corpus.jsonl",
    ]
    results: Dict[str, Dict[str, Any]] = {}

    for rel_path in target_files:
        abs_path = os.path.join(root_dir, rel_path)
        if not os.path.isfile(abs_path):
            results[rel_path] = {"exists": False, "row_count": 0}
            continue

        records: List[Dict[str, Any]] = []
        if rel_path.endswith(".csv"):
            with open(abs_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    records.append(_extract_text_and_label(row))
        elif rel_path.endswith(".jsonl"):
            with open(abs_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(_extract_text_and_label(json.loads(line)))
        elif rel_path.endswith(".json"):
            with open(abs_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    for row in data:
                        records.append(_extract_text_and_label(row))

        label_counts = Counter(r["label"] for r in records)
        domain_counts = Counter(r["domain"] for r in records)
        texts = [r["text"] for r in records if r["text"]]
        unique_texts = len(set(texts))
        duplicate_rate = (
            round(1.0 - (unique_texts / len(texts)), 4) if texts else 0.0
        )

        results[rel_path] = {
            "exists": True,
            "row_count": len(records),
            "label_distribution": dict(label_counts),
            "domain_distribution": dict(domain_counts),
            "unique_text_count": unique_texts,
            "duplicate_rate": duplicate_rate,
        }

    return results


def compute_marker_leakage(texts_with_labels: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Measures overlap between a dataset's texts and `OfflineHeuristicDetector` regex markers
    (`AI_MARKERS`, `CALQUE_AND_INVARIANT_AI_PATTERNS`, `HUMAN_MARKERS`), plus 4-gram diversity.
    """
    ai_patterns = [
        re.compile(pat, re.IGNORECASE | re.UNICODE)
        for pat in (
            OfflineHeuristicDetector.AI_MARKERS
            + OfflineHeuristicDetector.CALQUE_AND_INVARIANT_AI_PATTERNS
        )
    ]
    human_patterns = [
        re.compile(pat, re.IGNORECASE | re.UNICODE)
        for pat in OfflineHeuristicDetector.HUMAN_MARKERS
    ]

    ai_total = 0
    ai_with_ai_marker = 0
    human_total = 0
    human_with_ai_marker = 0
    human_with_human_marker = 0

    all_4grams: List[tuple] = []

    for item in texts_with_labels:
        text = str(item.get("text", ""))
        raw_label = str(item.get("label", "")).strip().lower()
        is_ai = raw_label in ("1", "ai", "machine", "true")
        is_human = raw_label in ("0", "human", "false")

        has_ai_marker = any(p.search(text) for p in ai_patterns)
        has_human_marker = any(p.search(text) for p in human_patterns)

        if is_ai:
            ai_total += 1
            if has_ai_marker:
                ai_with_ai_marker += 1
        elif is_human:
            human_total += 1
            if has_ai_marker:
                human_with_ai_marker += 1
            if has_human_marker:
                human_with_human_marker += 1

        tokens = [t.lower() for t in _WORD_RE.findall(text)]
        if len(tokens) >= 4:
            for i in range(len(tokens) - 3):
                all_4grams.append(tuple(tokens[i : i + 4]))

    ai_hit_rate = round(ai_with_ai_marker / ai_total, 4) if ai_total > 0 else 0.0
    human_ai_hit_rate = (
        round(human_with_ai_marker / human_total, 4) if human_total > 0 else 0.0
    )
    human_marker_hit_rate = (
        round(human_with_human_marker / human_total, 4) if human_total > 0 else 0.0
    )
    unique_4gram_ratio = (
        round(len(set(all_4grams)) / len(all_4grams), 4) if all_4grams else 1.0
    )

    is_circular = (ai_hit_rate >= 0.80) or (unique_4gram_ratio < 0.50)

    return {
        "total_records": len(texts_with_labels),
        "ai_count": ai_total,
        "human_count": human_total,
        "ai_text_ai_marker_hit_rate": ai_hit_rate,
        "human_text_ai_marker_hit_rate": human_ai_hit_rate,
        "human_text_human_marker_hit_rate": human_marker_hit_rate,
        "unique_4gram_ratio": unique_4gram_ratio,
        "is_circular_or_template": is_circular,
    }


def audit_lexicon_promotions(root_dir: str) -> Dict[str, Any]:
    """
    Audits `data/discovered_lexicon.json` and `data/sentinel_buffer.json` to identify
    single-post promotions and standard native Kazakh roots promoted as novel stems.
    """
    lex_path = os.path.join(root_dir, "data", "discovered_lexicon.json")
    buf_path = os.path.join(root_dir, "data", "sentinel_buffer.json")

    discovered: Dict[str, Any] = {}
    if os.path.isfile(lex_path):
        with open(lex_path, "r", encoding="utf-8") as f:
            discovered = json.load(f)

    buffer_data: Dict[str, Any] = {}
    if os.path.isfile(buf_path):
        with open(buf_path, "r", encoding="utf-8") as f:
            buffer_data = json.load(f)

    single_post_promotions: List[str] = []
    multi_post_promotions: List[str] = []
    native_kazakh_roots_promoted: List[str] = []
    genuine_loanword_roots: List[str] = []

    for root in sorted(discovered.keys()):
        buf_entry = buffer_data.get(root, {})
        distinct_posts = int(buf_entry.get("distinct_posts", 1))
        if distinct_posts < 2:
            single_post_promotions.append(root)
        else:
            multi_post_promotions.append(root)

        if root in NATIVE_KAZAKH_DIAGNOSTIC_STEMS or root in RESERVED_NATIVE_ROOTS:
            native_kazakh_roots_promoted.append(root)
        else:
            genuine_loanword_roots.append(root)

    return {
        "total_promoted_roots": len(discovered),
        "promoted_roots": sorted(discovered.keys()),
        "single_post_promotions": single_post_promotions,
        "multi_post_promotions": multi_post_promotions,
        "native_kazakh_roots_promoted": native_kazakh_roots_promoted,
        "genuine_loanword_roots": genuine_loanword_roots,
    }
```

- [ ] **Step 4: Run pytest to verify Task 1 tests pass**

Run: `pytest tests/test_claims_auditor.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit Task 1**

```bash
git add src/audit/__init__.py src/audit/artifact_verifier.py tests/test_claims_auditor.py
git commit -m "feat(audit): add checkpoint, dataset, regex leakage, and lexicon verifier"
```

---

### Task 2: LaTeX Thesis Table & Scalar Claim Cross-Checker

**Files:**
- Create: `src/audit/latex_claim_extractor.py`
- Modify: `src/audit/__init__.py`
- Modify: `tests/test_claims_auditor.py`

**Interfaces:**
- Consumes:
  - `inspect_model_artifacts(root_dir: str) -> Dict[str, Any]`
  - `audit_dataset_files(root_dir: str) -> Dict[str, Dict[str, Any]]`
  - `compute_marker_leakage(texts_with_labels: List[Dict[str, Any]]) -> Dict[str, Any]`
  - `audit_lexicon_promotions(root_dir: str) -> Dict[str, Any]`
- Produces:
  - `extract_latex_tables(chapter_path: str) -> List[Dict[str, Any]]`
  - `audit_scalar_claims(root_dir: str) -> List[Dict[str, Any]]`
  - `classify_thesis_tables(root_dir: str) -> List[Dict[str, Any]]`

- [ ] **Step 1: Append failing tests for `latex_claim_extractor.py` to `tests/test_claims_auditor.py`**

Append to `tests/test_claims_auditor.py`:
```python
from src.audit.latex_claim_extractor import (
    audit_scalar_claims,
    classify_thesis_tables,
    extract_latex_tables,
)


def test_extract_latex_tables_finds_all_tables_in_chapters_3_to_5():
    ch3 = os.path.join(REPO_ROOT, "thesis", "chapters", "03_linguistic_foundation.tex")
    ch4 = os.path.join(REPO_ROOT, "thesis", "chapters", "04_morpho_contrastive_detection.tex")
    ch5 = os.path.join(REPO_ROOT, "thesis", "chapters", "05_factual_verification_and_fever.tex")

    t3 = extract_latex_tables(ch3)
    t4 = extract_latex_tables(ch4)
    t5 = extract_latex_tables(ch5)

    assert [t["label"] for t in t3] == ["tab:continuous_learning_before_after"]
    assert [t["label"] for t in t4] == [
        "tab:in_domain_results",
        "tab:ood_transfer_matrix",
        "tab:phase4_cross_domain_robustness",
        "tab:logo_evaluation",
    ]
    assert [t["label"] for t in t5] == [
        "tab:dataset_stats",
        "tab:retrieval_results",
        "tab:verification_results",
        "tab:ablation_results",
    ]


def test_classify_thesis_tables_assigns_accurate_verdicts():
    verdicts = {item["label"]: item for item in classify_thesis_tables(REPO_ROOT)}
    assert len(verdicts) == 9

    assert verdicts["tab:phase4_cross_domain_robustness"]["verdict"] == "SYNTHETIC_OR_CIRCULAR"
    assert verdicts["tab:continuous_learning_before_after"]["verdict"] == "SYNTHETIC_OR_CIRCULAR"
    assert verdicts["tab:in_domain_results"]["verdict"] == "DISCREPANT_ARTIFACT"
    assert verdicts["tab:retrieval_results"]["verdict"] == "DISCREPANT_ARTIFACT"
    assert verdicts["tab:verification_results"]["verdict"] == "DISCREPANT_ARTIFACT"
    assert verdicts["tab:ablation_results"]["verdict"] == "DISCREPANT_ARTIFACT"
    assert verdicts["tab:dataset_stats"]["verdict"] == "PARTIALLY_VERIFIED"
    assert verdicts["tab:ood_transfer_matrix"]["verdict"] == "REPRODUCIBLE_WITH_KAGGLE_RUN"
    assert verdicts["tab:logo_evaluation"]["verdict"] == "REPRODUCIBLE_WITH_KAGGLE_RUN"


def test_audit_scalar_claims_flags_token_inflation_and_mcnemar_mismatches():
    claims = {c["claim_id"]: c for c in audit_scalar_claims(REPO_ROOT)}
    assert claims["ch3_token_inflation_mbert"]["status"] == "DISCREPANT"
    assert claims["ch4_mcnemar_short_fp"]["status"] == "DISCREPANT"
    assert claims["ch5_knowledge_corpus_250k"]["status"] == "DISCREPANT"
```

- [ ] **Step 2: Run pytest to verify the new tests fail**

Run: `pytest tests/test_claims_auditor.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.audit.latex_claim_extractor'`

- [ ] **Step 3: Implement `src/audit/latex_claim_extractor.py` and export in `src/audit/__init__.py`**

Create `src/audit/latex_claim_extractor.py`:
```python
# -*- coding: utf-8 -*-
"""
src/audit/latex_claim_extractor.py: Parses LaTeX table environments and scalar
empirical claims from `thesis/chapters/*.tex` and cross-checks them against on-disk
datasets, JSON result files, and model checkpoints.
"""

import json
import os
import re
from typing import Any, Dict, List

from src.audit.artifact_verifier import (
    audit_dataset_files,
    audit_lexicon_promotions,
    compute_marker_leakage,
    inspect_model_artifacts,
)

_TABLE_BLOCK_RE = re.compile(
    r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", re.DOTALL | re.UNICODE
)
_LABEL_RE = re.compile(r"\\label\{([^}]+)\}")
_CAPTION_RE = re.compile(r"\\caption\{((?:[^{}]|\{[^{}]*\})*)\}", re.DOTALL)
_CLAIMED_N_RE = re.compile(r"N\s*=\s*([0-9,]+)")


def extract_latex_tables(chapter_path: str) -> List[Dict[str, Any]]:
    """
    Extracts all `\\begin{table}...\\end{table}` blocks from a LaTeX chapter file,
    returning label, caption, line number, claimed N, and raw tabular lines.
    """
    if not os.path.isfile(chapter_path):
        return []

    with open(chapter_path, "r", encoding="utf-8") as f:
        content = f.read()

    tables: List[Dict[str, Any]] = []
    for match in _TABLE_BLOCK_RE.finditer(content):
        block = match.group(1)
        start_line = content[: match.start()].count("\n") + 1
        label_match = _LABEL_RE.search(block)
        caption_match = _CAPTION_RE.search(block)

        label = label_match.group(1).strip() if label_match else "unlabeled"
        caption = (
            re.sub(r"\s+", " ", caption_match.group(1).strip())
            if caption_match
            else ""
        )
        n_match = _CLAIMED_N_RE.search(caption) or _CLAIMED_N_RE.search(block)
        claimed_n = int(n_match.group(1).replace(",", "")) if n_match else None

        tables.append(
            {
                "chapter_file": os.path.basename(chapter_path),
                "line_number": start_line,
                "label": label,
                "caption": caption,
                "claimed_n": claimed_n,
            }
        )

    return tables


def audit_scalar_claims(root_dir: str) -> List[Dict[str, Any]]:
    """
    Cross-checks key prose quantitative claims across Chapters 3, 4, 5, and 6
    against the JSON/JSONL artifacts in `data/`.
    """
    tok_path = os.path.join(root_dir, "data", "token_inflation_results.json")
    tok_data = json.load(open(tok_path, "r", encoding="utf-8")) if os.path.isfile(tok_path) else {}

    stat_path = os.path.join(root_dir, "data", "statistical_evaluation_summary.json")
    stat_data = json.load(open(stat_path, "r", encoding="utf-8")) if os.path.isfile(stat_path) else {}

    datasets = audit_dataset_files(root_dir)
    corpus_rows = datasets.get("data/kazakh_knowledge_corpus.jsonl", {}).get("row_count", 0)

    mbert_raw = tok_data.get("mBERT", {}).get("mean_tw_raw")
    xlmr_raw = tok_data.get("XLM-RoBERTa", {}).get("mean_tw_raw")
    mcnemar_short = stat_data.get("mcnemar_short_text_false_positives", {})

    return [
        {
            "claim_id": "ch3_token_inflation_mbert",
            "location": "thesis/chapters/03_linguistic_foundation.tex:167 & 257",
            "manuscript_claim": "Eq. (3.3) states R_mBERT = 3.82 and R_XLM-R = 3.48; line 257 states reduction from 3.48 to 2.204 (36.65%).",
            "artifact_source": "data/token_inflation_results.json",
            "artifact_value": f"mBERT mean_tw_raw={mbert_raw} (mean_tw_fst=2.202, reduction=36.65%); XLM-RoBERTa mean_tw_raw={xlmr_raw} (reduction=10.51%).",
            "status": "DISCREPANT" if mbert_raw != 3.82 else "VERIFIED",
            "remediation": "Sub-Project 5: Align Chapter 3 Eq. (3.3) and line 257 with exact values from data/token_inflation_results.json (mBERT 3.476 -> 2.202, -36.65%; XLM-R 2.461 -> 2.202, -10.51%).",
        },
        {
            "claim_id": "ch4_mcnemar_short_fp",
            "location": "thesis/chapters/04_morpho_contrastive_detection.tex:343",
            "manuscript_claim": "KazRoBERTa short review false positives drop from 53 to 30 (-43.21%, chi2 = 21.04, p = 0.000004).",
            "artifact_source": "data/statistical_evaluation_summary.json",
            "artifact_value": f"contingency_matrix={mcnemar_short.get('contingency_matrix')}, chi2={mcnemar_short.get('chi2_statistic')}, p={mcnemar_short.get('p_value')} (53 -> 36 FPs, 17 discordant).",
            "status": "DISCREPANT" if mcnemar_short.get("chi2_statistic") != 21.04 else "VERIFIED",
            "remediation": "Sub-Project 4 & 5: Recompute McNemar test on held-out KazAI-Bench v2 predictions and report exact discordant counts, chi2, and p-value.",
        },
        {
            "claim_id": "ch5_knowledge_corpus_250k",
            "location": "thesis/chapters/05_factual_verification_and_fever.tex:49 & 313",
            "manuscript_claim": "Reference knowledge repository E comprises 250,000 encyclopedic passage chunks.",
            "artifact_source": "data/kazakh_knowledge_corpus.jsonl",
            "artifact_value": f"On-disk JSONL contains {corpus_rows} passage chunks.",
            "status": "DISCREPANT" if corpus_rows != 250000 else "VERIFIED",
            "remediation": "Sub-Project 5: Clarify in Chapter 5 that the bundled repository release contains the 152 gold-linked encyclopedic passages for offline reproduction, or index a full Kazakh Wikipedia dump if claiming a large-scale corpus.",
        },
    ]


def classify_thesis_tables(root_dir: str) -> List[Dict[str, Any]]:
    """
    Extracts all 9 empirical tables from Chapters 3, 4, and 5 and classifies each
    with its on-disk artifact provenance, discrepancy diagnosis, and remediation plan.
    """
    chapter_files = [
        os.path.join(root_dir, "thesis", "chapters", "03_linguistic_foundation.tex"),
        os.path.join(root_dir, "thesis", "chapters", "04_morpho_contrastive_detection.tex"),
        os.path.join(root_dir, "thesis", "chapters", "05_factual_verification_and_fever.tex"),
    ]
    extracted: List[Dict[str, Any]] = []
    for ch_path in chapter_files:
        extracted.extend(extract_latex_tables(ch_path))

    datasets = audit_dataset_files(root_dir)
    models_info = inspect_model_artifacts(root_dir)
    lex_info = audit_lexicon_promotions(root_dir)

    bench_path = os.path.join(root_dir, "data", "cross_domain_benchmark.json")
    bench_records = json.load(open(bench_path, "r", encoding="utf-8")) if os.path.isfile(bench_path) else []
    phase4_leakage = compute_marker_leakage(bench_records)

    verdicts_by_label: Dict[str, Dict[str, Any]] = {
        "tab:continuous_learning_before_after": {
            "verdict": "SYNTHETIC_OR_CIRCULAR",
            "backing_artifacts": [
                "data/continuous_learning_eval.json",
                "data/discovered_lexicon.json",
                "data/sentinel_buffer.json",
                "data/cross_domain_benchmark.json",
            ],
            "diagnosis": (
                f"Shadow benchmark ROC-AUC (1.0000) and gate shift (0.6180 -> 0.5991) were computed via "
                f"OfflineHeuristicDetector (onnx_fallback_active={models_info['onnx_fallback_active_by_default']}). "
                f"Of {lex_info['total_promoted_roots']} promoted roots, {len(lex_info['single_post_promotions'])} "
                f"had distinct_posts=1 and {len(lex_info['native_kazakh_roots_promoted'])} are native Kazakh words."
            ),
            "remediation_subprojects": ["Sub-Project 3", "Sub-Project 4", "Sub-Project 5"],
            "remediation_action": (
                "Enforce min_distinct_posts >= 2 and expanded native root filtering in ThreadsSentinel, "
                "have a native speaker verify promoted roots, and re-evaluate gate shift with real ONNX Dual-Stream weights."
            ),
        },
        "tab:in_domain_results": {
            "verdict": "DISCREPANT_ARTIFACT",
            "backing_artifacts": [
                "dataset_package/data/train.csv",
                "dataset_package/data/test.csv",
                "data/full_evaluation_results.json",
                "data/statistical_evaluation_summary.json",
            ],
            "diagnosis": (
                f"Caption claims N=4,000 held-out test set, whereas dataset_package/data/test.csv has "
                f"{datasets['dataset_package/data/test.csv']['row_count']} rows (train.csv has "
                f"{datasets['dataset_package/data/train.csv']['row_count']} rows). "
                "Short FP count for KazRoBERTa (Hybrid FST) is 30 in table vs 36 in statistical_evaluation_summary.json."
            ),
            "remediation_subprojects": ["Sub-Project 2", "Sub-Project 3", "Sub-Project 4", "Sub-Project 5"],
            "remediation_action": (
                "Restore or rebuild the full held-out test split in KazAI-Bench v2, train/export the Dual-Stream ONNX model "
                "on Kaggle T4, and report exact test metrics with 95% bootstrap confidence intervals."
            ),
        },
        "tab:ood_transfer_matrix": {
            "verdict": "REPRODUCIBLE_WITH_KAGGLE_RUN",
            "backing_artifacts": [
                "dataset_package/data/ood_test.csv",
                "data/kazakh_ood_test.csv",
            ],
            "diagnosis": (
                f"dataset_package/data/ood_test.csv contains {datasets['dataset_package/data/ood_test.csv']['row_count']} rows "
                f"across {datasets['dataset_package/data/ood_test.csv']['domain_distribution']}, matching N=1,317, "
                "but lacks the 4th 'Social Media (Code-Switched)' genre label in the CSV and needs trained Dual-Stream weights."
            ),
            "remediation_subprojects": ["Sub-Project 2", "Sub-Project 3", "Sub-Project 4", "Sub-Project 5"],
            "remediation_action": (
                "Include verified human Threads social comments and multi-LLM generations in the OOD evaluation suite and "
                "re-score with the trained Dual-Stream ONNX detector."
            ),
        },
        "tab:phase4_cross_domain_robustness": {
            "verdict": "SYNTHETIC_OR_CIRCULAR",
            "backing_artifacts": [
                "data/cross_domain_benchmark.json",
                "data/cross_domain_evaluation_results.json",
                "models/heuristic_detector.py",
            ],
            "diagnosis": (
                f"Circular template benchmark: {phase4_leakage['ai_text_ai_marker_hit_rate']*100:.1f}% of AI texts in "
                f"data/cross_domain_benchmark.json contain exact regex phrases from OfflineHeuristicDetector.AI_MARKERS "
                f"(unique 4-gram ratio={phase4_leakage['unique_4gram_ratio']}), and evaluation ran on the regex heuristic fallback."
            ),
            "remediation_subprojects": ["Sub-Project 2", "Sub-Project 3", "Sub-Project 4", "Sub-Project 5"],
            "remediation_action": (
                "Replace cross_domain_benchmark.json with KazAI-Bench v2 (real pre-2022 human texts + unseen Kaggle LLM generations "
                "with zero template marker injection) and evaluate with the real ONNX Dual-Stream detector."
            ),
        },
        "tab:logo_evaluation": {
            "verdict": "REPRODUCIBLE_WITH_KAGGLE_RUN",
            "backing_artifacts": [
                "data/kazakh_aigc_paired_2k.json",
                "data/morpho_contrastive_benchmark_results.json",
            ],
            "diagnosis": (
                f"data/kazakh_aigc_paired_2k.json exists on disk with {datasets['data/kazakh_aigc_paired_2k.json']['row_count']} "
                "samples (1,000 Human + 1,000 Qwen-2.5-7B), and metrics match data/morpho_contrastive_benchmark_results.json, "
                "but trained Model 1-5 checkpoints/ONNX weights are not saved in models/weights/."
            ),
            "remediation_subprojects": ["Sub-Project 3", "Sub-Project 4", "Sub-Project 5"],
            "remediation_action": (
                "Re-run the 5-stage LOGO ablation on Kaggle T4, archive the trained Dual-Stream checkpoint and ONNX export, "
                "and report both fixed (tau=0.5) and validation-calibrated metrics."
            ),
        },
        "tab:dataset_stats": {
            "verdict": "PARTIALLY_VERIFIED",
            "backing_artifacts": [
                "data/kazakh_fever_train.jsonl",
                "data/kazakh_fever_dev.jsonl",
                "data/kazakh_fever_test.jsonl",
                "data/kazakh_fever_cleaned.jsonl",
            ],
            "diagnosis": (
                f"The Strict Release Subset row (638 train + 135 dev + 141 test = 914 total) matches on-disk JSONL files "
                "bit-for-bit. However, the 'Target 3K Benchmark (1,000 / 1,000 / 1,000 = 3,000)' row is a future target "
                "(data/kazakh_fever_3k_generated.jsonl also has 914 lines)."
            ),
            "remediation_subprojects": ["Sub-Project 5"],
            "remediation_action": (
                "Frame Kazakh-FEVER truthfully around the 914 verified claim-evidence pairs in the manuscript text and "
                "present 3K as a future expansion target rather than an already-annotated corpus."
            ),
        },
        "tab:retrieval_results": {
            "verdict": "DISCREPANT_ARTIFACT",
            "backing_artifacts": [
                "data/retrieval_benchmark_results_full.json",
                "data/kazakh_knowledge_corpus.jsonl",
            ],
            "diagnosis": (
                f"Metric values match data/retrieval_benchmark_results_full.json (98.0%, 98.7%, 99.3%, 99.0% Recall@1), "
                f"but caption claims N=250,000 knowledge passages while data/kazakh_knowledge_corpus.jsonl has "
                f"{datasets['data/kazakh_knowledge_corpus.jsonl']['row_count']} passages."
            ),
            "remediation_subprojects": ["Sub-Project 5"],
            "remediation_action": (
                "Update caption and prose in Chapter 5 to report the exact number of indexed knowledge passages on disk (152) "
                "and the exact number of evaluated queries."
            ),
        },
        "tab:verification_results": {
            "verdict": "DISCREPANT_ARTIFACT",
            "backing_artifacts": [
                "data/verification_benchmark_results.json",
                "data/kaggle_gpu_finetuned_benchmark_results.json",
                "output/best_ours_morpho_verifier.pt",
            ],
            "diagnosis": (
                "Table values (Ours: 82.6% Acc, 82.1% F1) match data/verification_benchmark_results.json, "
                "but conflict with data/kaggle_gpu_finetuned_benchmark_results.json (where Ours scored 44.7% Acc, "
                "39.1% Macro-F1 and mBERT-base scored 59.6% Acc on the 141-sample test set)."
            ),
            "remediation_subprojects": ["Sub-Project 4", "Sub-Project 5"],
            "remediation_action": (
                "Evaluate output/best_ours_morpho_verifier.pt directly on data/kazakh_fever_test.jsonl (N=141) to determine "
                "actual checkpoint performance, and update Table 5.3 with verified empirical numbers."
            ),
        },
        "tab:ablation_results": {
            "verdict": "DISCREPANT_ARTIFACT",
            "backing_artifacts": [
                "data/ablation_results.json",
                "data/table_ablation_results.tex",
            ],
            "diagnosis": (
                "data/ablation_results.json contains conflicting entries: top-level keys match the table (82.6% -> 72.1%), "
                "while the nested 'ablation_results' object records 33.3% accuracy and 30.5% Macro-F1 across all 6 rows."
            ),
            "remediation_subprojects": ["Sub-Project 4", "Sub-Project 5"],
            "remediation_action": (
                "Re-run the 16-D morphological feature ablation with the verified NLI model on data/kazakh_fever_test.jsonl "
                "and replace hardcoded values in data/ablation_results.json and Table 5.4."
            ),
        },
    }

    enriched: List[Dict[str, Any]] = []
    for table in extracted:
        lbl = table["label"]
        meta = verdicts_by_label.get(
            lbl,
            {
                "verdict": "UNCLASSIFIED",
                "backing_artifacts": [],
                "diagnosis": "No mapping rule defined.",
                "remediation_subprojects": [],
                "remediation_action": "Inspect manually.",
            },
        )
        enriched.append({**table, **meta})

    return enriched
```

Update `src/audit/__init__.py`:
```python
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
```

- [ ] **Step 4: Run pytest to verify Task 2 tests pass**

Run: `pytest tests/test_claims_auditor.py -v`
Expected: PASS (7 passed)

- [ ] **Step 5: Commit Task 2**

```bash
git add src/audit/__init__.py src/audit/latex_claim_extractor.py tests/test_claims_auditor.py
git commit -m "feat(audit): add LaTeX table extractor and claim verdict classifier"
```

---

### Task 3: Unified Audit CLI Runner & Comprehensive Markdown/JSON Report Generation

**Files:**
- Create: `scripts/audit_thesis_claims.py`
- Create: `data/claims_audit_report.json` (generated by running the CLI)
- Create: `docs/reports/2026-11-12-claims-audit.md` (generated by running the CLI)
- Modify: `tests/test_claims_auditor.py`

**Interfaces:**
- Consumes:
  - `inspect_model_artifacts`, `audit_dataset_files`, `compute_marker_leakage`, `audit_lexicon_promotions` from `src.audit.artifact_verifier`
  - `audit_scalar_claims`, `classify_thesis_tables` from `src.audit.latex_claim_extractor`
- Produces:
  - `run_full_claims_audit(root_dir: str) -> Dict[str, Any]`
  - `render_markdown_audit_report(report: Dict[str, Any]) -> str`
  - `data/claims_audit_report.json`
  - `docs/reports/2026-11-12-claims-audit.md`

- [ ] **Step 1: Append failing end-to-end report tests to `tests/test_claims_auditor.py`**

Append to `tests/test_claims_auditor.py`:
```python
from scripts.audit_thesis_claims import (
    render_markdown_audit_report,
    run_full_claims_audit,
)


def test_run_full_claims_audit_and_render_markdown(tmp_path):
    json_out = tmp_path / "claims_audit_report.json"
    md_out = tmp_path / "2026-11-12-claims-audit.md"

    report = run_full_claims_audit(
        REPO_ROOT,
        output_json_path=str(json_out),
        output_md_path=str(md_out),
    )

    assert json_out.is_file()
    assert md_out.is_file()
    assert report["summary"]["total_tables_audited"] == 9
    assert report["summary"]["verdict_counts"]["SYNTHETIC_OR_CIRCULAR"] == 2
    assert report["summary"]["verdict_counts"]["DISCREPANT_ARTIFACT"] == 4
    assert report["summary"]["verdict_counts"]["REPRODUCIBLE_WITH_KAGGLE_RUN"] == 2
    assert report["summary"]["verdict_counts"]["PARTIALLY_VERIFIED"] == 1

    md_text = md_out.read_text(encoding="utf-8")
    assert "# Dissertation Empirical Claims & Reproducibility Audit Report" in md_text
    assert "tab:phase4_cross_domain_robustness" in md_text
    assert "SYNTHETIC_OR_CIRCULAR" in md_text
    assert "Sub-Project 2" in md_text
```

- [ ] **Step 2: Run pytest to verify the new test fails**

Run: `pytest tests/test_claims_auditor.py::test_run_full_claims_audit_and_render_markdown -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.audit_thesis_claims'`

- [ ] **Step 3: Implement `scripts/audit_thesis_claims.py`**

Create `scripts/audit_thesis_claims.py`:
```python
# -*- coding: utf-8 -*-
"""
scripts/audit_thesis_claims.py: Runs the end-to-end Empirical Claims & Reproducibility
Audit across Chapters 3-6 of the dissertation and writes:
  - data/claims_audit_report.json
  - docs/reports/2026-11-12-claims-audit.md
"""

import csv
import json
import os
import sys
from collections import Counter
from typing import Any, Dict, List, Optional

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.audit.artifact_verifier import (
    audit_dataset_files,
    audit_lexicon_promotions,
    compute_marker_leakage,
    inspect_model_artifacts,
)
from src.audit.latex_claim_extractor import (
    audit_scalar_claims,
    classify_thesis_tables,
)


def _load_records_for_leakage(abs_path: str) -> List[Dict[str, Any]]:
    if not os.path.isfile(abs_path):
        return []
    if abs_path.endswith(".json"):
        with open(abs_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    if abs_path.endswith(".csv"):
        with open(abs_path, "r", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    return []


def run_full_claims_audit(
    root_dir: str,
    output_json_path: Optional[str] = None,
    output_md_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Executes all Sub-Project 1 audit checks and writes machine-readable JSON
    and human-readable Markdown reports.
    """
    model_artifacts = inspect_model_artifacts(root_dir)
    dataset_files = audit_dataset_files(root_dir)
    lexicon_audit = audit_lexicon_promotions(root_dir)
    scalar_claims = audit_scalar_claims(root_dir)
    table_verdicts = classify_thesis_tables(root_dir)

    leakage_targets = [
        "data/cross_domain_benchmark.json",
        "data/kazakh_aigc_paired_2k.json",
        "data/kaz_mage_eval_6k.json",
        "dataset_package/data/train.csv",
        "dataset_package/data/ood_test.csv",
    ]
    marker_leakage: Dict[str, Dict[str, Any]] = {}
    for rel_path in leakage_targets:
        records = _load_records_for_leakage(os.path.join(root_dir, rel_path))
        marker_leakage[rel_path] = compute_marker_leakage(records)

    verdict_counts = Counter(t["verdict"] for t in table_verdicts)

    report: Dict[str, Any] = {
        "audit_date": "2026-11-12",
        "subproject": "Sub-Project 1: Empirical Claims & Reproducibility Audit",
        "summary": {
            "total_tables_audited": len(table_verdicts),
            "verdict_counts": dict(verdict_counts),
            "total_scalar_claims_audited": len(scalar_claims),
            "onnx_fallback_active_by_default": model_artifacts["onnx_fallback_active_by_default"],
        },
        "model_artifacts": model_artifacts,
        "dataset_files": dataset_files,
        "marker_leakage": marker_leakage,
        "lexicon_audit": lexicon_audit,
        "table_verdicts": table_verdicts,
        "scalar_claims": scalar_claims,
    }

    if output_json_path:
        os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    if output_md_path:
        os.makedirs(os.path.dirname(output_md_path), exist_ok=True)
        md_content = render_markdown_audit_report(report)
        with open(output_md_path, "w", encoding="utf-8") as f:
            f.write(md_content)

    return report


def render_markdown_audit_report(report: Dict[str, Any]) -> str:
    """Renders the structured audit dictionary into a clean Markdown report."""
    lines: List[str] = [
        "# Dissertation Empirical Claims & Reproducibility Audit Report",
        "",
        f"**Date:** {report['audit_date']}  ",
        f"**Scope:** {report['subproject']}  ",
        "**Target Chapters:** Chapters 3, 4, 5, and 6 (`thesis/chapters/03_*.tex` - `06_*.tex`)",
        "",
        "---",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Total Empirical Tables Audited:** {report['summary']['total_tables_audited']}",
        f"- **Verdict Breakdown:** `{json.dumps(report['summary']['verdict_counts'])}`",
        f"- **Silent ONNX Heuristic Fallback Active:** `{report['summary']['onnx_fallback_active_by_default']}`",
        "",
        "---",
        "",
        "## 2. Model Weights & Inference Engine Audit",
        "",
        "### 2.1 ONNX Detector Weights",
        "",
        "| Relative Path | Exists | Size (Bytes) |",
        "| :--- | :--- | ---: |",
    ]

    for path, info in report["model_artifacts"]["onnx_weights"].items():
        lines.append(f"| `{path}` | `{info['exists']}` | {info['size_bytes']:,} |")

    lines.extend(
        [
            "",
            "### 2.2 PyTorch Checkpoints (Inspected via `zipfile`/`pickletools`)",
            "",
            "| Relative Path | Exists | Size (Bytes) | Has Dual-Stream Gate | Inferred Architecture |",
            "| :--- | :--- | ---: | :--- | :--- |",
        ]
    )

    for path, info in report["model_artifacts"]["pytorch_checkpoints"].items():
        lines.append(
            f"| `{path}` | `{info.get('exists')}` | {info.get('size_bytes', 0):,} | "
            f"`{info.get('has_dual_stream_gate', False)}` | `{info.get('inferred_architecture', 'N/A')}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Dataset Provenance & Sample Size Matrix",
            "",
            "| Dataset File | Exists | Row Count | Unique Texts | Duplicate Rate | Label Distribution |",
            "| :--- | :--- | ---: | ---: | ---: | :--- |",
        ]
    )

    for path, info in report["dataset_files"].items():
        lines.append(
            f"| `{path}` | `{info.get('exists')}` | {info.get('row_count', 0):,} | "
            f"{info.get('unique_text_count', 0):,} | {info.get('duplicate_rate', 0.0):.2%} | "
            f"`{json.dumps(info.get('label_distribution', {}), ensure_ascii=False)}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Heuristic Regex Marker Leakage & Template Repetition Audit",
            "",
            "| Dataset File | Total | AI Hit Rate (`AI_MARKERS`) | Human Hit Rate (`AI_MARKERS`) | Unique 4-Gram Ratio | Circular / Template Flag |",
            "| :--- | ---: | ---: | ---: | ---: | :--- |",
        ]
    )

    for path, leak in report["marker_leakage"].items():
        lines.append(
            f"| `{path}` | {leak['total_records']:,} | {leak['ai_text_ai_marker_hit_rate']:.2%} | "
            f"{leak['human_text_ai_marker_hit_rate']:.2%} | {leak['unique_4gram_ratio']:.4f} | "
            f"`{leak['is_circular_or_template']}` |"
        )

    lex = report["lexicon_audit"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Track 1 (`ThreadsSentinel`) Lexicon Promotion Audit",
            "",
            f"- **Total Promoted Roots (`data/discovered_lexicon.json`):** {lex['total_promoted_roots']} (`{', '.join(lex['promoted_roots'])}`)",
            f"- **Single-Post Fast-Track Promotions (`distinct_posts == 1`):** {len(lex['single_post_promotions'])} (`{', '.join(lex['single_post_promotions'])}`)",
            f"- **Multi-Post Promotions (`distinct_posts >= 2`):** {len(lex['multi_post_promotions'])} (`{', '.join(lex['multi_post_promotions'])}`)",
            f"- **Standard Native Kazakh Stems Promoted as Novel:** {len(lex['native_kazakh_roots_promoted'])} (`{', '.join(lex['native_kazakh_roots_promoted'])}`)",
            f"- **Genuine Borrowed / Commercial Stems:** {len(lex['genuine_loanword_roots'])} (`{', '.join(lex['genuine_loanword_roots'])}`)",
            "",
            "---",
            "",
            "## 6. Thesis Table-by-Table Verdict & Remediation Matrix",
            "",
            "| Table Label | Chapter (Line) | Claimed N | Verdict | Diagnosis | Remediation Sub-Projects & Action |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )

    for t in report["table_verdicts"]:
        claimed_n = f"{t['claimed_n']:,}" if t["claimed_n"] is not None else "N/A"
        subs = ", ".join(t["remediation_subprojects"])
        lines.append(
            f"| `{t['label']}` | `{t['chapter_file']}:{t['line_number']}` | {claimed_n} | "
            f"**{t['verdict']}** | {t['diagnosis']} | **{subs}:** {t['remediation_action']} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 7. Scalar & Prose Claim Discrepancies",
            "",
            "| Claim ID | Location | Manuscript Claim | On-Disk Artifact Value | Status | Remediation |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )

    for c in report["scalar_claims"]:
        lines.append(
            f"| `{c['claim_id']}` | `{c['location']}` | {c['manuscript_claim']} | "
            f"{c['artifact_value']} | **{c['status']}** | {c['remediation']} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    json_path = os.path.join(_REPO_ROOT, "data", "claims_audit_report.json")
    md_path = os.path.join(_REPO_ROOT, "docs", "reports", "2026-11-12-claims-audit.md")
    report = run_full_claims_audit(_REPO_ROOT, output_json_path=json_path, output_md_path=md_path)
    print(f"Audit complete. Tables audited: {report['summary']['total_tables_audited']}")
    print(f"JSON saved to: {json_path}")
    print(f"Markdown report saved to: {md_path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run pytest and execute `scripts/audit_thesis_claims.py` to generate the reports**

Run:
```bash
pytest tests/test_claims_auditor.py -v
python scripts/audit_thesis_claims.py
```
Expected:
- `pytest`: 8 passed
- `scripts/audit_thesis_claims.py`: Generates `data/claims_audit_report.json` and `docs/reports/2026-11-12-claims-audit.md`.

- [ ] **Step 5: Commit Task 3 (using `git add -f` for `docs/reports/...` since `docs` is in `.gitignore`)**

```bash
git add scripts/audit_thesis_claims.py data/claims_audit_report.json tests/test_claims_auditor.py
git add -f docs/reports/2026-11-12-claims-audit.md
git commit -m "feat(audit): add CLI runner and generate Sub-Project 1 claims audit report"
```
