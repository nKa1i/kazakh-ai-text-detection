# Improvement 6 Report: Eliminate Remaining Legacy Hardcoded Benchmarks & Sync Live UI Telemetry to `_v2`

**Date:** 2026-11-15  
**Scope:** Replace legacy hardcoded verification/2D Trust Matrix benchmarks in `scripts/run_verification_benchmark.py` with live model evaluations, sync UI telemetry and Methodology Drawer (`"en"` and `"kz"`) to `_v2` and verified `Kazakh-FEVER` (`N = 141`) benchmarks, fix dynamic `FPR@95%TPR` rendering in `ui/highlighting.py`, mirror changes byte-for-byte to `hf_space/`, and expand regression tests.  
**Status:** Completed and verified (`107 passed, 0 failed` across 7 pytest suites).

---

## 1. Benchmark Engine Overhaul (`scripts/run_verification_benchmark.py`)

Legacy hardcoded baseline metrics (`64.2% / 71.8% / 82.6%`) and synthetic 2D Trust Matrix tuples (`p_support = 0.90 / 0.65 / 0.15`, `p_refute = 0.05 / 0.15 / 0.70`, `p_ai = 0.05 / 0.88 / 0.92`) were replaced with live evaluation helpers:

- `_resolve_repo_path`, `_normalize_fever_records`, `_init_live_ai_detector`, `load_verified_model_benchmark_table`, and `evaluate_live_trust_matrix_items`.
- `format_verification_latex_table` default caption updated to `"Fact verification performance on the Kazakh-FEVER held-out test benchmark ($N = 141$)."`.
- CLI `main()` defaults updated (`--gold data/kazakh_fever_test.jsonl`, `--output_latex data/table2_verification_main_results.tex`, `--output_json data/verification_benchmark_results.json`, `--max_cd_samples 100`).
- `scripts/package_nli_kaggle_kernel.py` was left untouched.

### Regenerated `data/verification_benchmark_results.json` & `data/table2_verification_main_results.tex`

Executed:

```powershell
C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe scripts/run_verification_benchmark.py --output_json data/verification_benchmark_results.json --output_latex data/table2_verification_main_results.tex
```

**Held-Out `Kazakh-FEVER` Test (`N = 141`, JSON exact / LaTeX 1-decimal):**

| Model | Accuracy (%) | Macro-F1 (%) | FEVER Score (%) | Hard NEI F1 (%) |
|---|---|---|---|---|
| `mBERT-base` | 55.3 | 52.4 | 55.3 | 48.3 |
| `XLM-RoBERTa-base` | 49.6 | 44.9 | 49.6 | 46.2 |
| `KazRoBERTa` | 52.5 | 47.4 | 52.5 | 36.4 |
| `KazRoBERTa + Gated Morpho` | 53.2 | 47.9 | 53.2 | 36.1 |
| `mDeBERTa-v3-base-xnli (Zero-shot)` | 51.1 | 50.6 | 51.1 | 52.2 |
| `mDeBERTa-v3-base-xnli (Fine-tuned)` | 55.3 | 50.7 | 55.3 | 46.2 |
| `Ours (mDeBERTa-v3-xnli + Gated Morpho)` | 56.0 | 52.0 | 56.0 | 45.8 |
| `Baseline (BM25 + Lexical Overlap)` | 49.65 (49.6) | 43.93 (43.9) | 49.65 (49.6) | 25.81 (25.8) |
| `Ours (Hybrid BM25 + 16-D Morpho NLI)` | **56.74** (**56.7**) | **55.13** (**55.1**) | **56.74** (**56.7**) | **47.31** (**47.3**) |

**Live 2D Trust Matrix Evaluation (`241` total items = `141` `Kazakh-FEVER` test + `100` `KazAI-Bench v2` cross-domain via `ONNXDualStreamDetector` + `TrustworthyDocumentVerifier` in `morpho` mode):**
- Quadrants: `Q1 = 166`, `Q2 = 27`, `Q3 = 45`, `Q4 = 3`
- Mean Composite Trust Score: `0.6454608393074579` (`0.6455`)

---

## 2. Live UI Telemetry & Methodology Sync (`ui/highlighting.py`, `ui/app.py`)

1. **`ui/highlighting.py::render_continuous_learning_card`**:
   - Replaced hardcoded `FPR@95%TPR = 0.0000` with dynamic `fpr_at_95 = float(guard.get("aggregate_fpr_at_95_tpr_after", guard.get("fpr_at_95_tpr_after", 0.0)))`, rendering `FPR@95%TPR = 0.5440` for `continuous_learning_eval_v2.json` while preserving `0.0000` when unit tests pass `0.0`.
2. **`ui/app.py::load_continuous_learning_telemetry(lang="en", prefer_v2=True)`**:
   - Defaults to Track 1 `_v2` artifacts (`discovered_lexicon_v2.json` and `continuous_learning_eval_v2.json`: `12/12` confirmed loanwords including `адрес`, social OOV stems `2067 -> 2017` (`-2.42%`, `-50`), zero regression at `ROC-AUC = 0.8800`, `FPR@95%TPR = 0.5440`), with clean fallback to v1 (`discovered_lexicon.json`, `continuous_learning_eval.json`) when `prefer_v2=False` or `_v2` artifacts are absent.
3. **`ui/app.py::render_methodology_markdown(lang)` (`"en"` & `"kz"`)**:
   - Kept existing Kaz-MAGE `Q1`-`Q4` table, `switch_ui_language` 63-output Gradio contract, zero-emoji constraint, and the 36-claim diagnostic table (`100.00%` / `66.67%`, now explicitly labeled as the Diagnostic `N = 36` Benchmark).
   - Added bilingual verified tables for **KazAI-Bench v2** (`N = 400` test / `N = 500` 5-genre cross-domain / Track 1 `v2`, including Stage 5 Teacher `94.25%` Acc / `0.9823` ROC-AUC, Task 6 Distilled CPU Student `86.25%` Acc / `16.66 ms`, SP3 CPU ONNX `84.00%` Acc / `2.72 ms` / `0.8803` CD ROC-AUC) and **Held-Out Kazakh-FEVER (`N = 141`)** (`56.74%` / `55.13%` / `47.31%` end-to-end; `56.03%` / `51.96%` / `45.83%` neural cross-encoder; `57.78%` / `55.55%` Dev calibration).

---

## 3. Hugging Face Space Bundle Parity (`hf_space/`)

Copied byte-for-byte with verified SHA256 matches (while retaining v1 fallback files `hf_space/data/discovered_lexicon.json` and `hf_space/data/continuous_learning_eval.json`):

- `ui/app.py` == `hf_space/ui/app.py` (`5D05DBE26DF33DAA6E7FA35F0621F3F8600416358D41E99E57167C2792B43A37`)
- `ui/highlighting.py` == `hf_space/ui/highlighting.py` (`2C9A4D590CA474A6BD769C8D52CEA17BB0DCD3C73F377439E8843F663E8FF308`)
- `data/discovered_lexicon_v2.json` == `hf_space/data/discovered_lexicon_v2.json` (`88E3268B82EFCA070B5C6BA4185F9EE745EBDA338A897665C527E6418FA17DA4`)
- `data/continuous_learning_eval_v2.json` == `hf_space/data/continuous_learning_eval_v2.json` (`6234032FBB241E13509F1870C21B7A3CDCD706023D8DE5F20445750CCCACC37D`)

---

## 4. Verification & Regression Test Results

Updated `tests/test_ui_continuous_learning_card.py`, `tests/test_ui_integration.py`, and `tests/test_run_verification_benchmark.py`, then executed:

```powershell
C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest `
  tests/test_run_verification_benchmark.py `
  tests/test_ui_continuous_learning_card.py `
  tests/test_ui_integration.py `
  tests/test_ui_verification.py `
  tests/test_ui_verification_2d_matrix.py `
  tests/test_hf_space_bundle.py `
  tests/test_package_nli_kaggle_kernel.py -q
```

**Observed Output:** `107 passed, 4 warnings in 45.96s` (0 failures, 0 skipped; all 4 warnings are pre-existing Gradio 6.0 `gr.Blocks(...)` keyword deprecation notices).
