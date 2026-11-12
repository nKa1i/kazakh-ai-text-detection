# Sub-Project 1 Design Specification: Empirical Claims & Reproducibility Audit

**Date:** 2026-11-12  
**Repository:** `kazakh-ai-text-detection`  
**Target Scope:** Sub-Project 1 of 5 (Defense Remediation Roadmap)  
**Status:** Approved for Implementation

---

## 1. Problem Statement & Motivation

During pre-defense inspection of the Master's dissertation (`thesis/chapters/03_linguistic_foundation.tex` through `06_system_explainability_and_conclusion.tex`) and repository artifacts, multiple structural discrepancies were identified between manuscript claims and on-disk code/data artifacts:

1. **Missing ONNX Detector Weights & Silent Heuristic Fallback:**
   - Neither `models/weights/model_quantized.onnx` nor `models/weights/model.onnx` exists on disk.
   - `ONNXDualStreamDetector` (`models/document_detector.py`) silently sets `self.is_onnx_active = False` and delegates all inference to `OfflineHeuristicDetector` (`models/heuristic_detector.py`), which scores text via regex lists (`AI_MARKERS`, `CALQUE_AND_INVARIANT_AI_PATTERNS`, `HUMAN_MARKERS`).
2. **Circular Template Benchmark in Phase 4 (`tab:phase4_cross_domain_robustness`):**
   - `data/cross_domain_benchmark.json` ($N=500$) was constructed from synthetic sentence templates that directly embed phrases from `OfflineHeuristicDetector.AI_MARKERS` (e.g., `"жүйелі түрде"`). The reported `1.0000` ROC-AUC, `0.0000` FPR@95%TPR, and `100.0%` 5-family attribution accuracy measure regex self-matching rather than neural cross-domain generalization.
3. **Dataset Size & Split Discrepancies:**
   - Chapter 4 claims a 12,848-sample `KazAI-Detect` benchmark split into 8,848 training samples and $N=4,000$ held-out test samples (`tab:in_domain_results`). On disk, `dataset_package/data/train.csv` has 8,848 rows, `dataset_package/data/ood_test.csv` has 1,317 rows, and `data/kazakh_aigc_paired_2k.json` has 2,000 rows, but `dataset_package/data/test.csv` contains only 67 rows.
   - Chapter 5 claims a 250,000-passage knowledge corpus (`tab:retrieval_results`) and a 3,000-claim target benchmark (`tab:dataset_stats`), whereas `data/kazakh_knowledge_corpus.jsonl` on disk contains 152 passages and the strict verified splits (`train`/`dev`/`test`) total 914 claims (`638 + 135 + 141`).
4. **Conflicting Result JSONs vs. Manuscript Tables:**
   - `data/verification_benchmark_results.json` reports `82.6%` accuracy for `Ours (Hybrid + Morpho)` (matching `tab:verification_results`), whereas `data/kaggle_gpu_finetuned_benchmark_results.json` records `44.7%` accuracy (`59.6%` for `mBERT-base`), and `data/ablation_results.json` contains both a `33.3%` flat nested dictionary and hardcoded top-level values.
   - Chapter 3 Eq. (3.3) cites $\mathcal{R}_{\text{mBERT}} = 3.82$ and $\mathcal{R}_{\text{XLM-R}} = 3.48$, while `data/token_inflation_results.json` records `mBERT: 3.476` and `XLM-RoBERTa: 2.461`.
5. **Single-Post Fast-Track Promotion & Native Root Leakage in Track 1 (`tab:continuous_learning_before_after`):**
   - `data/discovered_lexicon.json` promoted 10 roots, 7 of which (`билет`, `жиіркеніш`, `мазақ`, `ниет`, `официант`, `қайнат`, `қонақ`) were promoted via single-post (`distinct_posts == 1`) voiceless coda assimilation, and 8 of which (`жиіркеніш`, `мазақ`, `ниет`, `сөйле`, `сөйлеу`, `қайнат`, `қалдыр`, `қонақ`) are standard native Kazakh words not covered by `RESERVED_NATIVE_ROOTS` in `src/auto_fst/guard.py`.

Before rebuilding benchmarks (Sub-Project 2), retraining/exporting ONNX weights on Kaggle T4 (Sub-Project 3), re-running evaluations (Sub-Project 4), and rewriting Chapters 3–6 (Sub-Project 5), we need a deterministic, automated **Empirical Claims & Reproducibility Auditor** that catalogs every empirical table and quantitative claim in the dissertation and maps it to its exact on-disk provenance and remediation action.

---

## 2. Architecture & Component Design

Sub-Project 1 introduces a self-contained audit package `src/audit/` and a CLI entry point `scripts/audit_thesis_claims.py` that run in standard CPU Python without requiring `torch`.

```
src/audit/
├── __init__.py
├── artifact_verifier.py      # Inspects datasets, ONNX/PT checkpoints, regex leakage, and lexicon promotions
└── latex_claim_extractor.py  # Parses thesis/chapters/*.tex tables/claims and cross-checks against artifacts
scripts/
└── audit_thesis_claims.py    # Runs full audit and writes JSON + Markdown report
data/
└── claims_audit_report.json  # Machine-readable audit output
docs/reports/
└── 2026-11-12-claims-audit.md # Comprehensive human-readable remediation matrix
tests/
└── test_claims_auditor.py    # Unit and integration tests for all audit modules
```

### 2.1 `src/audit/artifact_verifier.py`

Provides four deterministic verification functions:

1. **`inspect_model_artifacts(root_dir: str) -> Dict[str, Any]`**
   - Checks existence and byte sizes of ONNX detector paths (`models/weights/model_quantized.onnx`, `models/weights/model.onnx`, `hf_space/models/weights/model_quantized.onnx`).
   - Checks PyTorch checkpoints (`output/best_ours_morpho_verifier.pt`) using Python's standard library `zipfile` and `pickletools` (zero `torch` dependency). Extracts parameter key prefixes (`encoder.*`, `classifier.*`, presence/absence of `fst_stream`, `gate`, or `supcon` heads) to verify whether the checkpoint is the Chapter 5 NLI verifier (`MorphoVerifier`) or the Chapter 4 Dual-Stream detector.

2. **`audit_dataset_files(root_dir: str) -> Dict[str, Dict[str, Any]]`**
   - Audits key CSV, JSON, and JSONL datasets in `dataset_package/data/` and `data/`:
     - `dataset_package/data/train.csv`
     - `dataset_package/data/test.csv`
     - `dataset_package/data/ood_test.csv`
     - `data/cross_domain_benchmark.json`
     - `data/kazakh_aigc_paired_2k.json`
     - `data/kaz_mage_eval_6k.json`
     - `data/kaz_multi_domain_train_6k.json`
     - `data/kazakh_fever_train.jsonl`, `data/kazakh_fever_dev.jsonl`, `data/kazakh_fever_test.jsonl`
     - `data/kazakh_knowledge_corpus.jsonl`
   - Returns exact row/record counts, label distributions, domain/genre counts, and duplicate text rates.

3. **`compute_marker_leakage(texts_with_labels: List[Dict[str, Any]]) -> Dict[str, Any]`**
   - Compiles regex lists directly from `OfflineHeuristicDetector.AI_MARKERS`, `OfflineHeuristicDetector.CALQUE_AND_INVARIANT_AI_PATTERNS`, and `OfflineHeuristicDetector.HUMAN_MARKERS`.
   - Computes:
     - `ai_text_ai_marker_hit_rate`: fraction of AI-labeled texts matching $\ge 1$ regex in `AI_MARKERS` or `CALQUE_AND_INVARIANT_AI_PATTERNS`.
     - `human_text_ai_marker_hit_rate`: fraction of human-labeled texts matching $\ge 1$ AI marker regex.
     - `human_text_human_marker_hit_rate`: fraction of human-labeled texts matching $\ge 1$ regex in `HUMAN_MARKERS`.
     - `unique_4gram_ratio`: ratio of unique word 4-grams to total word 4-grams across the corpus (low values indicate synthetic sentence templates).
     - `is_circular_or_template`: boolean flag set to `True` when `ai_text_ai_marker_hit_rate >= 0.80` or `unique_4gram_ratio < 0.50`.

4. **`audit_lexicon_promotions(root_dir: str) -> Dict[str, Any]`**
   - Loads `data/discovered_lexicon.json` and `data/sentinel_buffer.json`.
   - Identifies roots promoted with `distinct_posts < 2` (`single_post_promotions`).
   - Checks promoted roots against a curated diagnostic list of common native Kazakh stems (`NATIVE_KAZAKH_DIAGNOSTIC_STEMS`, including `сөйле`, `сөйлеу`, `қайнат`, `қалдыр`, `қонақ`, `ниет`, `мазақ`, `жиіркеніш`) vs. genuine loanwords (`билет`, `официант`) to quantify native-stem false discovery rate in Track 1.

### 2.2 `src/audit/latex_claim_extractor.py`

Provides structured extraction and cross-verification of all empirical tables and headline claims in `thesis/chapters/03_*.tex` through `06_*.tex`:

1. **`extract_latex_tables(chapter_path: str) -> List[Dict[str, Any]]`**
   - Parses `\begin{table}...\end{table}` blocks in a `.tex` file.
   - Extracts `label` (`\label{tab:...}`), `caption`, `chapter_file`, `line_number`, claimed sample size `claimed_n` (from `$N=...$` in caption or surrounding text), and raw row values.

2. **`classify_thesis_tables(root_dir: str) -> List[Dict[str, Any]]`**
   - Evaluates all 8 empirical tables across Chapters 3, 4, and 5 against the artifact audit results and assigns each a standardized verdict category:
     - `VERIFIED_ON_DISK`: Claimed sample counts and metrics match non-circular on-disk artifacts (`tab:dataset_stats` for the 914 strict subset).
     - `REPRODUCIBLE_WITH_KAGGLE_RUN`: Underlying training/evaluation splits exist (`train.csv`, `ood_test.csv`, `kazakh_aigc_paired_2k.json`), or require re-running GPU training/evaluation and exporting ONNX weights (`tab:in_domain_results`, `tab:ood_transfer_matrix`, `tab:logo_evaluation`, `tab:verification_results`, `tab:ablation_results`).
     - `SYNTHETIC_OR_CIRCULAR`: Benchmark dataset exhibits $\ge 80\%$ regex leakage with `OfflineHeuristicDetector.AI_MARKERS` or uses silent heuristic fallback (`tab:phase4_cross_domain_robustness`, `tab:continuous_learning_before_after`).
     - `DISCREPANT_ARTIFACT`: On-disk artifact size or JSON metric conflicts with manuscript text (`tab:retrieval_results` claiming $N=250,000$ passages vs. 152 in `data/kazakh_knowledge_corpus.jsonl`; Chapter 3 token inflation numbers $3.82 / 3.48$ vs. `3.476 / 2.461` in `data/token_inflation_results.json`; Chapter 4 McNemar $\chi^2 = 21.04$ vs. `15.0588` in `data/statistical_evaluation_summary.json`).

### 2.3 `scripts/audit_thesis_claims.py`

- Runs `inspect_model_artifacts`, `audit_dataset_files`, `compute_marker_leakage` (across `cross_domain_benchmark.json`, `kazakh_aigc_paired_2k.json`, `kaz_mage_eval_6k.json`, `dataset_package/data/train.csv`, `dataset_package/data/ood_test.csv`), `audit_lexicon_promotions`, and `classify_thesis_tables`.
- Serializes the full structured report to `data/claims_audit_report.json`.
- Generates a human-readable Markdown report at `docs/reports/2026-11-12-claims-audit.md` containing:
  1. Executive Summary of Audit Findings
  2. Model Weights & Inference Engine Audit (`ONNX` absence + `.pt` zip inspection)
  3. Dataset Provenance & Sample Size Matrix
  4. Regex Marker Leakage & Template Duplication Analysis
  5. Track 1 (`ThreadsSentinel`) Lexicon Promotion Audit
  6. Table-by-Table Thesis Verdict & Remediation Matrix (mapping each table to Sub-Projects 2–5)

---

## 3. Global Constraints

1. **Zero Decorative Emojis:** No decorative emojis in any Python source file, test, JSON output, or Markdown report.
2. **Zero Local `torch` Dependency:** All checkpoint inspections must use Python standard library `zipfile` and `pickletools` so the audit suite runs in the local CPU environment.
3. **Strict File Invariance:** Do not modify `aist2026/paper.tex` or existing thesis `.tex` files during Sub-Project 1 (thesis modifications occur in Sub-Project 5 after new benchmarks and models are run).
4. **Deterministic Execution:** Running `python scripts/audit_thesis_claims.py` must be idempotent and complete in $< 15$ seconds on CPU.
