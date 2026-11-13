# Kazakh-FEVER Checkpoint Evaluation & 16-D Morphological Ablation Report

**Generated:** 2026-11-13T11:20:24.957291+00:00
**Checkpoint:** `C:\Users\Roza\Desktop\projects\kazakh-ai-text-detection\output\best_ours_morpho_verifier.pt`
**Backbone:** `kz-transformers/kaz-roberta-conversational`
**Test Set:** `C:\Users\Roza\Desktop\projects\kazakh-ai-text-detection\data\kazakh_fever_test.jsonl` (N = 141)
**Knowledge Corpus:** `C:\Users\Roza\Desktop\projects\kazakh-ai-text-detection\data\kazakh_knowledge_corpus.jsonl` (articles = 152)
**Evaluation Protocol:** `oracle_gold_evidence_plus_hard_nei_distractor`

## 1. Checkpoint Verification

- **Model Class:** `MorphoNLIVerifier`
- **Strict State-Dict Load:** `True`
- **Checkpoint Keys Loaded:** 105 (source keys: 105)
- **Stripped Non-Parameter Buffers:** `[]`
- **Classifier Head Shape:** `(3, 784)`
- **Gold Label Distribution:** `SUPPORTED=61`, `REFUTES=33`, `NOT_ENOUGH_INFO=47`

## 2. 16-D Morphological Feature Ablation Study (Legacy Parity)

| Configuration | Masked Feature Indices | Accuracy (%) | Macro-F1 (%) | Strict FEVER (%) | Hard NEI F1 (%) | Delta Acc | Delta Macro-F1 | Delta NEI F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ours (Full Morpho Cross-Encoder) | `none` | 33.33 | 30.52 | 33.33 | 41.18 | +0.00 | +0.00 | +0.00 |
| - Negation Alignment | `2` | 33.33 | 30.52 | 33.33 | 41.18 | +0.00 | +0.00 | +0.00 |
| - Temporal / Calendar Conflicts | `3` | 33.33 | 30.52 | 33.33 | 41.18 | +0.00 | +0.00 | +0.00 |
| - Evidentials & Epistemic Modals | `4, 5, 6, 7` | 33.33 | 30.52 | 33.33 | 41.18 | +0.00 | +0.00 | +0.00 |
| - FST Root Analysis | `8, 12, 13` | 34.04 | 31.79 | 34.04 | 40.94 | +0.71 | +1.27 | -0.23 |
| Surface Token Overlap Only | `0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15` | 34.75 | 32.33 | 34.75 | 41.86 | +1.42 | +1.81 | +0.68 |
| Text-Only (Zero Morpho Features) | `0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15` | 33.33 | 30.82 | 33.33 | 41.22 | +0.00 | +0.31 | +0.04 |

## 3. Corrected Semantic 16-D Morphological Ablation Study

Evaluates true semantic feature groups from `MorphologicalAffixExtractor.extract_features()` (dims `0..15`) relative to `Ours (Full Morpho Cross-Encoder)`.

| Configuration | Masked Feature Indices | Accuracy (%) | Macro-F1 (%) | Strict FEVER (%) | Hard NEI F1 (%) | Delta Acc | Delta Macro-F1 | Delta NEI F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ours (Full Morpho Cross-Encoder) [baseline] | `none` | 33.33 | 30.52 | 33.33 | 41.18 | +0.00 | +0.00 | +0.00 |
| - Negation Group (dims 0,1,2) | `0, 1, 2` | 33.33 | 30.52 | 33.33 | 41.18 | +0.00 | +0.00 | +0.00 |
| - Temporal (dim 3) | `3` | 33.33 | 30.52 | 33.33 | 41.18 | +0.00 | +0.00 | +0.00 |
| - Numeric Mismatch (dim 4) | `4` | 33.33 | 30.52 | 33.33 | 41.18 | +0.00 | +0.00 | +0.00 |
| - Evidentials & Modals (dims 5,6,7,8) | `5, 6, 7, 8` | 33.33 | 30.52 | 33.33 | 41.18 | +0.00 | +0.00 | +0.00 |
| - FST Morpho Group (dims 9,11,12,13) | `9, 11, 12, 13` | 34.04 | 31.79 | 34.04 | 40.94 | +0.71 | +1.27 | -0.23 |
| True Surface Overlap Only (keep dim 10 only) | `0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15` | 34.04 | 31.58 | 34.04 | 41.54 | +0.71 | +1.06 | +0.36 |
| Text-Only (Zero Morpho Features) | `0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15` | 33.33 | 30.82 | 33.33 | 41.22 | +0.00 | +0.31 | +0.04 |

## 4. Upstream Ablation Index Audit

- **Source:** `models/morpho_nli_verifier.py` lines `140-149 (ABLATION_MODES) vs 279-370 (extract_features)`
- **Finding:** Upstream MorphologicalAffixExtractor.ABLATION_MODES exhibits an off-by-one and incomplete feature-index mapping relative to the 16-D vector built in extract_features(). Both legacy-parity results (ablations / ablation_results) and true semantic feature groups (corrected_ablations) are reported without altering upstream ABLATION_MODES.

| Upstream Mode | Upstream Mask | Corrected Mode | True Semantic Mask | Discrepancy |
|---|---|---|---|---|
| - Negation Alignment | `2` | - Negation Group (dims 0,1,2) | `0, 1, 2` | Masks only dim 2 (neg_mismatch), leaving dims 0 (neg_c) and 1 (neg_e) active. |
| - Temporal / Calendar Conflicts | `3` | - Temporal (dim 3) | `3` | No discrepancy: accurately masks dim 3 (temporal_conflict). |
| - Evidentials & Epistemic Modals | `4, 5, 6, 7` | - Evidentials & Modals (dims 5,6,7,8) | `5, 6, 7, 8` | Off-by-one shift: masks dim 4 (num_mismatch) instead of dim 8 (modal_poss), leaving modal_poss unmasked while ablating numerical mismatch. |
| - FST Root Analysis | `8, 12, 13` | - FST Morpho Group (dims 9,11,12,13) | `9, 11, 12, 13` | Off-by-one and omission: mistakenly masks dim 8 (modal_poss) and omits dim 9 (fst_overlap) and dim 11 (lex_fst_divergence). |
| Surface Token Overlap Only | `0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15` | True Surface Overlap Only (keep dim 10 only) | `0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15` | Omits dim 9 (fst_overlap), keeping both dim 9 (fst_overlap) and dim 10 (surf_overlap) active instead of surface token overlap alone. |

## 5. Per-Class Metrics (Full Model vs Text-Only)

| Class | Support | Full Precision (%) | Full Recall (%) | Full F1 (%) | Text-Only F1 (%) |
|---|---:|---:|---:|---:|---:|
| SUPPORTED | 61 | 59.09 | 21.31 | 31.33 | 33.33 |
| REFUTES | 33 | 20.00 | 18.18 | 19.05 | 17.91 |
| NOT_ENOUGH_INFO | 47 | 31.46 | 59.57 | 41.18 | 41.22 |

## 6. Confusion Matrices

### 6.1 Ours (Full Morpho Cross-Encoder)

| Gold \ Predicted | SUPPORTED (0) | REFUTES (1) | NOT_ENOUGH_INFO (2) |
|---|---:|---:|---:|
| SUPPORTED (0) | 13 | 11 | 37 |
| REFUTES (1) | 3 | 6 | 24 |
| NOT_ENOUGH_INFO (2) | 6 | 13 | 28 |

### 6.2 Text-Only (Zero Morpho Features)

| Gold \ Predicted | SUPPORTED (0) | REFUTES (1) | NOT_ENOUGH_INFO (2) |
|---|---:|---:|---:|
| SUPPORTED (0) | 14 | 14 | 33 |
| REFUTES (1) | 3 | 6 | 24 |
| NOT_ENOUGH_INFO (2) | 6 | 14 | 27 |

## 7. Methodology Notes

- Evidence pairing reuses `scripts.train_nli_verifier.prepare_nli_pairs`: gold `evidence_sentences` are supplied for `SUPPORTED`/`REFUTES` claims and the most lexically overlapping corpus sentence serves as hard distractor evidence for `NOT_ENOUGH_INFO` claims.
- Transformer `[CLS]` embeddings (`h_cls`) are computed once per test claim-evidence pair under `model.eval()` and `torch.no_grad()`, then concatenated with each cloned/masked 16-D morphological vector before passing through `model.classifier`.
- Strict FEVER scoring reuses `scripts.run_verification_benchmark.compute_fever_score`.
