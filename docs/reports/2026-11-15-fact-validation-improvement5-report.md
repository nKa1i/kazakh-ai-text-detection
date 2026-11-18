# Improvement 5: Fact Validation & Live `TrustworthyDocumentVerifier` Upgrade Report

**Date:** 2026-11-15  
**Scope:** End-to-end fact verification pipeline (`verification/claim_extractor.py`, `models/morpho_nli_verifier.py`, `verification/verifier.py`, `scripts/evaluate_fever_checkpoint.py`), `hf_space/` bundle parity, unit/integration tests, and held-out evaluations across `kazakh_fever_benchmark.jsonl` (`N = 36`), `kazakh_fever_dev.jsonl` (`N = 135`), and `kazakh_fever_test.jsonl` (`N = 141`).

---

## 1. Executive Summary

Prior to Improvement 5, the live `TrustworthyDocumentVerifier` (`verification/verifier.py`, used by `ui/app.py` and `hf_space/`) in default `"morpho"` mode inspected only 3 of the 16 extracted features (`neg_mismatch`, `temp_conflict`, `stem_overlap` via symmetric Jaccard) and suffered destructive claim splitting, FST negation false positives, and rank-agnostic `REFUTES` candidate tie-breaking:
- **`data/kazakh_fever_benchmark.jsonl` (`N = 36`):** `"morpho"` regressed to **`80.56%` (`29/36`)** vs `"baseline"` `97.22%` (`35/36`).
- **`data/kazakh_fever_dev.jsonl` (`N = 135`):** `"morpho"` achieved `50.37%` NLI Accuracy.
- **`data/kazakh_fever_test.jsonl` (`N = 141`):** `"morpho"` achieved `52.48%` (`74/141`) NLI Accuracy.

After Improvement 5 (with **zero tuning on `data/kazakh_fever_test.jsonl`**):
1. **`benchmark_36` (`N = 36`):** `"morpho"` reaches **`100.00%` (`36/36`) NLI Accuracy** and **`100.00%` (`1.0000`) Macro-F1** (`+19.44 pp` over pre-upgrade `"morpho"`, `+2.78 pp` over `"baseline"`).
2. **`dev_135` (`N = 135`):** `"morpho"` improves to **`51.11%` NLI Accuracy** (`47.48%` Macro-F1, `51.11%` Strict FEVER), beating `"baseline"` (`45.19%` Acc / `40.91%` Macro-F1) by **`+5.92 pp` Acc / `+6.57 pp` Macro-F1**.
3. **`test_141` (`N = 141`):** `"morpho"` improves to **`56.74%` (`80/141`) NLI Accuracy**, **`55.13%` Macro-F1**, and **`56.74%` Strict FEVER** — a **`+4.26 pp`** gain over pre-upgrade `"morpho"` (`74/141`), **`+7.09 pp` Acc / `+11.20 pp` Macro-F1** over `"baseline"` (`49.65%` / `43.93%`), and higher held-out accuracy & Macro-F1 than raw oracle `best_ours_morpho_verifier.pt` (`56.03%` / `51.96%`) while running end-to-end in `11.40s` (`~81 ms/claim`) on CPU.
4. **Optional `"neural"` Mode & Calibrated Hybrid Evaluation:** Added `verifier_mode="neural"` (loading `output/best_ours_morpho_verifier.pt` with dev-calibrated priors `(0.0, -0.2, 0.2)`, meta-NEI detection, and clean runtime fallback to `"morpho"` if weights/deps are unavailable) and `compute_dev_calibrated_hybrid_metrics()` in `scripts/evaluate_fever_checkpoint.py`.
5. **100% `hf_space/` Parity & Tests:** Synced `models/morpho_nli_verifier.py`, `verification/claim_extractor.py`, and `verification/verifier.py` byte-for-byte to `hf_space/`, and verified **`115 passed, 0 failed`** across the 9-file verification test suite.

---

## 2. Engineering Changes Implemented

1. **Clause Extraction Fixes (`verification/claim_extractor.py`):**
   - Added `META_NEI_CLAUSE_RE` so claims containing explicit ungrounded disclaimers (`"мәтінде жоқ"`, `"ақпарат жоқ"`, `"дерек жоқ"`, `"мүлдем айтылмаған"`) stay intact rather than splitting mid-disclaimer.
   - Guarded dash-copula splits (`—`/`–`/`-`) against splitting pre-nominal modifiers (`"тұңғыш"`, `"алғашқы"`, `"ең"`, `"ірі"`, `"ұлы"`, `"негізгі"`, `"басты"`) and propagated sentence-final `"емес."` across coordinate nominal predicates.
   - Added `FINITE_CLAUSE_END_RE` checks in non-copula compound splitting so coordinate noun/adjective phrases (e.g., `"100-ден астам күн және жел электр станциялары..."`) are preserved as single atomic claims.

2. **Morphological & Contradiction Alignment (`models/morpho_nli_verifier.py`):**
   - Hardened `MorphologicalAffixExtractor._has_negation` with `NEGATION_FALSE_POSITIVES` (`немесе`, `көбейді`, `үлкейді`, `кеңейді`, `азайды`, `кемеді`, `албайт`, `климаты`, `аспабын`, `қамтамасыз`, `баулады`), `"мүліктік және мүліктік емес"` phrase normalization, and `NOMINAL_SUFFIX_AFTER_NEG` disambiguation so nominal/derivational suffixes (`-ма/-ме/-па/-пе/-ба/-бе` followed by `-ты/-ті/-сы/-сі/-лар/...`) do not false-trigger verbal negation.
   - Added `compute_claim_stem_coverage`, `has_meta_nei_marker`, `has_strict_numeric_conflict` (disjoint non-year quantities and `ROMAN_CENTURY_RE` Roman-numeral centuries), and `has_antonym_or_lexical_conflict` (`ANTONYM_PAIRS` + `"тек сот қана"` exclusivity).
   - Upgraded `OfflineHeuristicNLIVerifier.predict_pair` to detect meta-NEI markers (`NOT_ENOUGH_INFO`), subject entity substitution (`subj_match == 0.0` with `stem_overlap >= 0.55`), strict numeric conflicts, lexical antonym conflicts, and asymmetric directional claim-stem coverage (`claim_cov >= 0.72 and stem_overlap >= 0.25`).

3. **Live Facade Upgrade & Optional Neural Inference (`verification/verifier.py`):**
   - Updated `TrustworthyDocumentVerifier._select_best_evidence_and_predict` to track `(candidate, passage_rank, is_full_passage)` and score candidates using `stem_overlap * 20.0`, `rank_bonus = max(0.0, (2 - p_rank) * 1.5)`, and `sent_bonus = 1.0` for sentence-level matches, stopping low-overlap passages in lower BM25 ranks from hijacking verdict aggregation.
   - Extended `TrustworthyDocumentVerifier` with `verifier_mode="neural"` and `checkpoint_path: Optional[str] = None`, implementing self-contained checkpoint loading, dev-calibrated `neural_class_bias = (0.0, -0.2, 0.2)`, meta-NEI guard, numeric/temporal contradiction boost (`+0.35`), and `RuntimeWarning` fallback to `"morpho"` if dependencies or checkpoint weights are missing.

4. **Dev-Calibrated Hybrid Evaluation (`scripts/evaluate_fever_checkpoint.py`):**
   - Added `compute_dev_calibrated_hybrid_metrics()` (calibrated strictly on `data/kazakh_fever_dev.jsonl`, zero test-set tuning) and included `"hybrid_calibrated_metrics"` + Section 7 comparison tables in JSON and Markdown reports without modifying canonical `ablation_results` or `full_model_metrics`.

---

## 3. Verified Evaluation Results (`output/fact_validation_improvement5_metrics.json`)

### 3.1 End-to-End Document Verification (`TrustworthyDocumentVerifier` + BM25 Hybrid Retrieval)

Gold `dev_135` and `test_141` records were normalized identically to `FEVEREvaluator`'s 3-class schema (`SUPPORTS -> SUPPORTED`, `REFUTES -> REFUTED`, `NOT_ENOUGH_INFO -> NOT ENOUGH INFO`) with `evidence_id` mapped from `article_title` via `data/kazakh_knowledge_corpus.jsonl` (`""` for NEI claims).

| Split | Mode | Init (s) | Eval (s) | NLI Accuracy (%) | Macro-F1 (%) | Strict FEVER (%) | Ret Recall@5 (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| `benchmark_36` (`N = 36`) | `baseline` | 0.52 | 0.31 | 97.22 | 97.22 | 66.67 | 66.67 |
| `benchmark_36` (`N = 36`) | **`morpho` (upgraded)** | **0.49** | **2.72** | **100.00** | **100.00** | **66.67** | 66.67 |
| `benchmark_36` (`N = 36`) | `neural` (`loaded=True`) | 19.23 | 155.54 | 66.67 | 53.39 | 66.67 | 66.67 |
| `dev_135` (`N = 135`) | `baseline` | 0.52 | 1.18 | 45.19 | 40.91 | 45.19 | 66.67 |
| `dev_135` (`N = 135`) | **`morpho` (upgraded)** | **0.49** | **11.12** | **51.11** | **47.48** | **51.11** | 66.67 |
| `dev_135` (`N = 135`) | `neural` (`loaded=True`) | 19.23 | 559.47 | 55.56 | 46.88 | 54.81 | 66.67 |
| `test_141` (`N = 141`) | `baseline` | 0.52 | 1.30 | 49.65 | 43.93 | 49.65 | 66.67 |
| `test_141` (`N = 141`) | **`morpho` (upgraded)** | **0.49** | **11.40** | **56.74** | **55.13** | **56.74** | 66.67 |
| `test_141` (`N = 141`) | `neural` (`loaded=True`) | 19.23 | 588.21 | 51.77 | 41.46 | 51.77 | 66.67 |

Per-class F1 (`SUPPORTED` / `REFUTED` / `NOT ENOUGH INFO`) on held-out `test_141`:
- `baseline`: `63.89%` / `42.11%` / `25.81%`
- **`morpho` (upgraded):** **`65.63%`** / **`52.46%`** (recall `48.48%`, precision `57.14%`) / **`47.31%`**
- `neural`: `69.86%` / `46.51%` / `8.00%` (high `SUPPORTED`/`REFUTED` recall of `83.61%` / `60.61%`, but candidate-maxing over top-3 BM25 passages + sentences collapses `NOT ENOUGH INFO` recall to `4.26%`, keeping fast `"morpho"` as the optimal production default).

### 3.2 Oracle-Evidence Checkpoint Evaluation (`scripts/evaluate_fever_checkpoint.py`)

| Checkpoint | Split | Raw Acc (%) | Raw Macro-F1 (%) | Raw Hard NEI F1 (%) | Calibrated Hybrid Acc (%) | Calibrated Hybrid Macro-F1 (%) | Calibrated Hard NEI F1 (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| `best_ours_morpho_verifier.pt` (`mDeBERTa-v3-xnli`) | `dev_135` | 57.04 | 54.69 | 46.67 | **57.78** | **55.55** | **48.35** |
| `best_ours_morpho_verifier.pt` (`mDeBERTa-v3-xnli`) | `test_141` | 56.03 | 51.96 | 45.83 | 56.03 | 51.96 | 45.83 |
| `kaz_roberta_morpho_verifier.pt` (`KazRoBERTa`) | `dev_135` | 49.63 | 45.49 | 41.56 | **51.11** | **47.11** | **47.06** |
| `kaz_roberta_morpho_verifier.pt` (`KazRoBERTa`) | `test_141` | 53.90 | 48.73 | 38.10 | 53.19 | 48.00 | **41.76** |

Both checkpoints passed `strict_load_ok = true`.

---

## 4. Verification & Parity Checks

- **9-File Verification Pytest Suite:** Ran `pytest tests/test_morpho_nli_verifier.py tests/test_claim_extractor.py tests/test_document_verifier.py tests/test_nli_verifier.py tests/test_kazakh_fever.py tests/test_ui_verification.py tests/test_ui_verification_2d_matrix.py tests/test_subproject4_fever_eval.py tests/test_hf_space_bundle.py -q` -> **`115 passed, 0 failed`** (`3` Gradio `Blocks` theme deprecation warnings).
- **HF Space Bundle Parity:** `test_improvement5_fact_validation_parity` in `tests/test_hf_space_bundle.py` confirmed byte-for-byte identity for `models/morpho_nli_verifier.py`, `verification/claim_extractor.py`, and `verification/verifier.py` under `hf_space/`.
