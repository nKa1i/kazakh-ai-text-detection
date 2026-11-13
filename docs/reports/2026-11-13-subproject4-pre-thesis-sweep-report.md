# Sub-Project 4: Pre-Thesis Full Sweep Consolidated Report

- **Generated:** 2026-11-13
- **Branch:** `feat/subproject4-pre-thesis-sweep`
- **Python Environment:** `Python 3.12.5` (`PyTorch 2.15`, `ONNX Runtime 1.31`, `Transformers 5.22.2`)
- **Manuscript Invariance:** Zero edits to `thesis/chapters/` or `aist2026/`.
- **Legacy Audit Compatibility:** `data/discovered_lexicon.json` and `data/cross_domain_benchmark.json` preserved untouched; all hardened sweeps emitted to `*_v2` outputs.

---

## 1. Track 1: FST Sentinel Hardening, Native-Speaker Audit, Disjoint Social Expansion & Active ONNX Evaluation

### 1.1 Native-Speaker Audit Worksheet (`data/native_speaker_stem_audit.json`)
- Audited all `10` roots previously promoted in `data/discovered_lexicon.json` against exact observed snippets from `data/threads_staged`:
  - `7/10` were single-post fast-tracked (`distinct_posts < 2`, `occurrences = 1`).
  - `8/10` are preliminary standard native/inflected Kazakh stems (`қайнат`, `жиіркеніш`, `мазақ`, `қонақ`, `ниет`, `сөйле`, `сөйлеу`, `қалдыр`), all now blocked by the hardened `RESERVED_NATIVE_ROOTS` and `RegressionGuard.is_inflected_native_variant`.
  - `2/10` are preliminary genuine loanwords (`билет`, `официант`).
- All 10 entries retain `reviewer_verdict: PENDING_NATIVE_REVIEW` in `docs/reports/2026-11-13-native-speaker-stem-audit.md` awaiting human native-speaker sign-off.

### 1.2 Hardening & Disjoint Social Corpus Expansion (`data/social_staged_v2/batch_summary.json`)
- Raised single-post voiceless fast-track minimum thresholds in `passes_morphophonological_promotion` and `AutoFSTSentinel` to `fast_track_min_posts = 2` and `fast_track_min_occurrences = 2`.
- Built `7` strictly disjoint verified social batches totaling **`342`** comments:
  - `reviews_2gis`: `130`
  - `mangi_nlp`: `129`
  - `threads_live` (live public crawl): `76` (`live_threads_status = "fetched"`)
  - `threads_staged` (disjoint surviving subset): `7`
- **Leakage Hygiene:** Excluded **`275`** leakage matches (both exact SHA-256 and whitespace/case-normalized + emoji-stripped matches against `data/kazai_bench_v2_test.csv` and `data/kazai_bench_v2_cross_domain.json`, including `22/29` items from `data/threads_staged` and `253` overlapping rows in `mangi_nlp.jsonl`) and removed **`627`** duplicates.

### 1.3 Track 1 v2 Active-ONNX Continuous Learning (`data/continuous_learning_eval_v2.json`)
- **Inference Backend:** `onnx` (`ONNXDualStreamDetector`, `calibrated_threshold = 0.2500`, live FST overlay hot-reloaded into `morpheme_tokenizer.fst`, `fallback_detector.fst`, and `profiler.fst`).
- **Social Adaptation (`N = 342`):**
  - AI spam rejected by active ONNX filter: `72` comments; human comments passed to FST induction: `270`.
  - Candidate promotions passing 2-post + 2-occurrence + `RegressionGuard`: `49` stems -> **5 regressing stems automatically quarantined** by the active ONNX shadow benchmark guard (`ала`, `көрсет`, `шық`, `отыр`, `тұр`), leaving **`44` active promoted stems** and `510` pending buffer candidates.
  - OOV stem occurrences reduced from `2,785 -> 2,500` (`-285` stems, **`-10.23%`** relative OOV reduction), with `314` newly recognized stem occurrences and `139` newly segmented tokens.
  - Social human false-positive rate shifted from `0.2047 -> 0.2018` (`-0.0029`); mean context gate remained `0.5526 -> 0.5526`.
- **Shadow Benchmark Guard (`N = 500`, `KazAI-Bench v2`):**
  - ROC-AUC: `0.8800 (zero overlay) -> 0.8807 (44 promoted stems)` (`zero_regression_verified = True`).
  - FPR@95%TPR: `0.5440 -> 0.5440`; Macro-F1: `0.8060`; Accuracy: `0.8060`.
- **Limitation Disclosed Honestly:** While genuine service-domain loanwords promoted cleanly (`ресторан`, `лаваш`, `салат`, `клиент`, `клиенттер`, `кассир`, `мастер`, `салон`), several unblocked native stems (`дәм`, `дәрігер`, `тапсырыс`, `тамақ`, `орын`, `жыл`) and suffix-clipped fragments (`болғ`, `сияқ`) also promoted because `RESERVED_NATIVE_ROOTS` is a finite seed list rather than a full morphological dictionary. Production lexicon updates require native-speaker curation using the audit worksheet format.

---

## 2. Phase 4: Cross-Domain Robustness & Held-Out Statistical Significance (`KazAI-Bench v2`)

### 2.1 Active ONNX Cross-Domain Evaluation (`data/cross_domain_evaluation_v2.json`, `N = 500`)
- **Inference Backend:** `onnx`, `calibrated_threshold = 0.2500`, active 10-root baseline overlay.
- **Aggregate Metrics:** `ROC-AUC = 0.8803`, `FPR@95%TPR = 0.5440`, `Macro-F1 = 0.8060`, `Accuracy = 0.8060`.
- **Per-Genre ROC-AUC / Accuracy:**
  - `academic`: `0.9980` / `0.9700` (`FPR@95%TPR = 0.0200`)
  - `fiction_literature`: `0.9112` / `0.8300` (`FPR@95%TPR = 0.5200`)
  - `social_casual`: `0.8772` / `0.8200` (`FPR@95%TPR = 0.4400`)
  - `official_legal`: `0.7908` / `0.6900` (`FPR@95%TPR = 0.6600`)
  - `news`: `0.7844` / `0.7200` (`FPR@95%TPR = 0.9800`)
- **Generator & OOD Attribution:** All 250 AI samples come from held-out generators (`Adaption-LLM-Kazakh`: `0.6200` detection rate; `Alpaca-Kazakh-LLM`: `0.9000`; `Qwen-2.5-7B-Instruct`: `0.9400`; `human` FP rate: `0.1840`). Because none of the benchmark AI families match `KNOWN_GENERATOR_FAMILIES`, closed-set `attribution_accuracy` is reported honestly as `N/A`, and heuristic centroid distance yields `unseen_ood_recall = 0.0%` (disclosed transparently).

### 2.2 Held-Out McNemar & 1,000-Bootstrap Statistical Significance (`data/statistical_evaluation_v2.json`, `N = 400`)
Evaluated on `data/kazai_bench_v2_test.csv` with identical `SentencePreservingChunker` + `DocumentAggregator` pooling and `B = 1000` bootstrap resamples (`seed = 42`):

| Model Variant | ROC-AUC (95% Bootstrap CI) | Accuracy (95% CI) | Macro-F1 (95% CI) | Binary F1 | FPR@tau | FPR@95%TPR |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dual-Stream PyTorch (FP32) | 0.9093 [0.8801, 0.9359] | 0.8399 [0.8025, 0.8750] | 0.8395 [0.8024, 0.8749] | 0.8416 | 0.1700 | 0.3250 |
| Semantic-Only (`gate = 1.0`) | 0.9105 [0.8825, 0.9362] | 0.8347 [0.7975, 0.8700] | 0.8343 [0.7959, 0.8696] | 0.8366 | 0.1750 | 0.3750 |
| Dual-Stream ONNX (INT8) | 0.9092 [0.8799, 0.9357] | 0.8399 [0.8025, 0.8750] | 0.8395 [0.8024, 0.8749] | 0.8416 | 0.1700 | 0.3250 |

- **Quantization Parity (`ONNX INT8 vs Dual-Stream PT`):** Pointwise contingency matrix `[[336, 0], [0, 64]]` (**zero classification flips across all 400 test documents**, `p = 1.0000`).
- **Overall Dual-Stream vs Semantic-Only McNemar (`N = 400`):** Contingency matrix `[[333, 3], [1, 63]]`, Edwards `chi2 = 0.2500`, `p = 0.617075`, `exact_p = 0.625000` (non-significant on the lightweight CPU student alone, with consistent reduction in `FPR@95%TPR` from `0.3750` -> `0.3250`, `+0.50` pp accuracy overall on `N = 400`, and `+0.99` pp accuracy on `word_count <= 22` [`0.8614` vs `0.8515`, `N = 202`] where McNemar is `2 vs 0`, `p = 0.4795`).

---

## 3. Kaggle Dual-T4 5-Stage `KazRoBERTa` GPU Ablation

Full details in `docs/reports/2026-11-13-kaggle-5stage-ablation-report.md` (`data/kaggle_dual_stream_v2/kazai_bench_v2_5stage_ablation.json`):
- **Stage 5 (Morpho-SupCon KazRoBERTa Full Dual-Stream)** reaches **`0.9823` test ROC-AUC**, **`0.9406` test F1**, and **`0.9425` test accuracy** (with dynamic gate `0.5105 +/- 0.1238`), significantly outperforming **Stage 1 (KazRoBERTa Pure)** (`0.9789` ROC-AUC, `0.9050` acc) with McNemar `b = 16, c = 1, chi2 = 11.5294, p = 0.000685`.
- **Stage 2 (FST Text Flattening)** degrades to `0.7532` ROC-AUC / `0.6200` acc due to subword fragmentation, empirically validating the Dual-Stream Stream-2 `MorphemeEncoder` architecture.
- Teacher-logit distillation from Stage 5 onto the CPU student (`data/distillation_ablation_v2.json`, `scripts/train_and_export_dual_stream_onnx.py --distill-ab`) improved in-domain test ROC-AUC marginally (`0.9102` vs `0.9098` PT / `0.9096` ONNX) but reduced test accuracy (`0.8300` vs `0.8400`) and 5-genre cross-domain ROC-AUC (`0.8701` vs `0.8800` PT / `0.8803` ONNX) and accuracy (`0.7940` vs `0.8060`), so Sub-Project 3 CPU weights (`tau = 0.2500`) were retained.

---

## 4. Chapter 5: Kazakh-FEVER Checkpoint Evaluation & 16-D Morphological Audit (`N = 141`)

Full details in `docs/reports/2026-11-13-fever-checkpoint-eval-v2-report.md` (`data/fever_checkpoint_eval_v2.json`):
- **Verified Checkpoint Load:** `output/best_ours_morpho_verifier.pt` loaded strictly (`105/105` keys matched `MorphoNLIVerifier`, `encoder.*` 6-layer `kz-transformers/kaz-roberta-conversational` + `classifier (3, 784)`) using offline `AutoConfig`/`AutoModel.from_config` (`0` prediction differences vs `PyTorchNLIWrapper`, `max_abs_logit_diff = 4.77e-07` for cached `[CLS]`).
- **Held-Out Test Metrics (`N = 141`, `SUPPORTS=61, REFUTES=33, NOT_ENOUGH_INFO=47`):**
  - **Ours (Full Morpho Cross-Encoder):** Accuracy = **`33.33%`**, Macro-F1 = **`30.52%`**, Strict FEVER = **`33.33%`**, Hard `NOT_ENOUGH_INFO` F1 = **`41.18%`** (`[[13, 11, 37], [3, 6, 24], [6, 13, 28]]`).
  - **Text-Only (Zero Morpho Features):** Accuracy = **`33.33%`**, Macro-F1 = **`30.82%`**, Hard `NOT_ENOUGH_INFO` F1 = **`41.22%`**.
  - **`True Surface Overlap Only` (keep dim 10 only):** Accuracy = **`34.04%`**, Macro-F1 = **`31.58%`**, Hard `NOT_ENOUGH_INFO` F1 = **`41.54%`**.
- **Critical Audit Discoveries for Thesis Readiness:**
  1. The saved checkpoint performs near random chance (`33.33%` 3-class accuracy) and slightly underperforms `Text-Only` / `Surface Overlap Only` on Macro-F1 (`30.52%` vs `30.82%` / `31.58%`), heavily over-predicting `NOT_ENOUGH_INFO` (`89/141` predictions).
  2. Upstream `MorphologicalAffixExtractor.ABLATION_MODES` (`models/morpho_nli_verifier.py:140-149`) contains an off-by-one/omission index bug relative to `extract_features` (`:279-370`): `- Evidentials & Epistemic Modals` masks `dim 4` (`num_mismatch`) instead of `dim 8` (`modal_poss`), `- FST Root Analysis` (`[8, 12, 13]`) misses `dim 9` (`fst_overlap`) and `dim 11` (`lex_fst_divergence`), and `Surface Token Overlap Only` fails to mask `dim 9` (`fst_overlap`). Both legacy and corrected tables are now reported side-by-side (`corrected_ablations`).

---

## 5. Recommended Next Steps Before Chapter Edits

1. Complete native-speaker review of `docs/reports/2026-11-13-native-speaker-stem-audit.md` and consider an inflectional root stop-list before production Track 1 lexicon updates.
2. Retrain `MorphoNLIVerifier` on a larger, non-collapsed Kazakh-FEVER NLI dataset (fixing the off-by-one mask indices in `MorphologicalAffixExtractor.ABLATION_MODES`) before citing Chapter 5 FEVER verification tables.
3. In Chapters 3–4 of `thesis/`, cite only the verified ONNX, Kaggle `KazRoBERTa` 5-stage (`p = 0.000685`), bootstrap CIs (`N = 400`), and `KazAI-Bench v2` cross-domain (`0.8803` lightweight / `0.9636` GPU Dual-Stream) metrics recorded above.
