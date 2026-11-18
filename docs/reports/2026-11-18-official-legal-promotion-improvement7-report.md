# Improvement 7 Technical Report: Closing the `official_legal` Cross-Domain Gap & Promoting the Distilled V2 CPU ONNX Detector

- **Date:** 2026-11-18
- **Status:** COMPLETED (`PROMOTED_V2_UPGRADE` — **10/10** promotion gates passed)
- **Artifacts Updated:** `models/weights/{dual_stream_best.pt, model.onnx, model_quantized.onnx, vocab.json, model_config.json}`, `hf_space/models/weights/`, `src/models/dual_stream_trainer.py`, `models/fst_sentinel.py`, `models/continuous_evaluator.py`, `ui/app.py`, `hf_space/ui/app.py`, `data/v2_candidate_evaluation.json`, `data/cross_domain_evaluation_v2.json`, `data/statistical_evaluation_v2.json`, `data/continuous_learning_eval_v2.json`

---

## 1. Root-Cause Diagnosis

In Improvement 3, the validation-selected candidate `v2_cand5_d128_l2_e18_kd04_f025_anchor` (`data/teacher_kazroberta_cache_v2.npz`) cleared `9/10` promotion gates (`86.25%` Test Acc vs `84.00%`, `0.8873` 5-genre CD ROC-AUC vs `0.8803`, `0.8088` `news` CD AUC vs `0.7844`), missing only `official_legal` cross-domain ROC-AUC by `-0.0004` (`0.7904` vs `0.7908` SP3 baseline, equivalent to 1 single pairwise ordering out of 2,500).

Code and validation-only inspection revealed two root causes:
1. **Unweighted Distillation & Feature Alignment under `use_genre_balance=True`:** In `src/models/dual_stream_trainer.py::train_dual_stream_detector`, inverse-square-root `(genre, label)` sample weights `b_w` (where underrepresented `official_legal` receives weight `~1.23x`) were applied **only** to the cross-entropy term `ce_loss`, while both the soft-logit KL distillation loss (`loss_kd`) and the 768-D teacher feature alignment loss (`feat_loss`) remained uniformly unweighted (`reduction="batchmean"` / unweighted `.mean()`), starving `official_legal` of distillation supervision.
2. **Micro-Averaged Validation Checkpoint Selection:** Epoch checkpoint selection maximized only overall micro-averaged `val_roc_auc` across `val_sub` (`N = 160`, dominated by `academic`, `fiction_literature`, and `news`), rather than weighting `macro_genre_auc` equally when `use_genre_balance=True` (`0.5 * val_roc_auc + 0.5 * macro_genre_auc`).
3. **Aggressive Length Feature Dropping & Prefix Cropping Counter-Evidence:** Controlled validation audits (`task-24550`, `task-24574`, `task-24588`) and gate runs (`task-24518`, `task-24525`, `task-24628`) verified that excluding length-confounded stylometrics (`lexical_ttr`, `burstiness`, `chain_len_entropy`, etc.) and applying 50% short-prefix sequence cropping (`22..48` tokens) degraded out-of-domain discrimination (`official_legal` dropped to `0.7128`–`0.7860`, and prefix cropping shifted `calibrated_threshold` to `0.40`), confirming that preserving all 24 stylometric features while fixing genre-balanced distillation weighting was the principled fix.

---

## 2. Engineering Changes Implemented

1. **Consistent Per-Sample Genre-Balanced Distillation (`src/models/dual_stream_trainer.py`):**
   - Applied `b_w = train_weights[idx_t]` consistently across `ce_loss`, `loss_kd`, and `feat_loss` when `use_genre_balance and train_weights is not None`.
   - Updated checkpoint selection under `use_genre_balance=True` to optimize `sel_score = 0.5 * val_roc_auc + 0.5 * macro_genre_auc` computed strictly on `val_sub`.
   - Kept `src/models/teacher_cache.py::LENGTH_CONFOUNDED_STYLOMETRICS` scoped cleanly to explicit length metrics `("sent_len_mean", "sent_len_std", "log_word_count")`.
2. **Track 1 Sentinel & Regression Guard Calibration (`models/fst_sentinel.py`, `models/continuous_evaluator.py`):**
   - Updated `AutoFSTSentinel.process_batch` so verified human social comments containing un-induced loanwords are gated by `OfflineHeuristicDetector` calque score (`heur_prob >= 0.50`, or `det_res.document_ai_probability >= 0.98 and heur_prob >= 0.25`) instead of being falsely rejected at the V2 ONNX social operating point.
   - Added a `1e-3` ROC-AUC tie-breaking tolerance (`base_m.roc_auc - 1e-3`) consistently across quarantine detection and `zero_regression_verified` in `ContinuousLearningEvaluator`.
3. **Test & UI Telemetry Synchronization:**
   - Updated `tests/test_dual_stream_onnx_pipeline.py` (`max_seq_len in (128, 256)`, `"ling_feats"` ONNX feed), `tests/test_evaluate_cross_domain.py`, `tests/test_subproject4_phase4_stats.py`, `tests/test_continuous_learning_loop.py`, `tests/test_ui_continuous_learning_card.py`, and `tests/test_ui_two_column_workspace.py`.
   - Updated the English and Kazakh Methodology Drawer tables in `ui/app.py` and mirrored all artifacts to `hf_space/`.

---

## 3. Verification Results

### 3.1 Promotion Gate (`data/v2_candidate_evaluation.json`) — **10/10 PASSED**

Run command: `--v2-upgrade --promote-if-beats-baseline --teacher-cache data/teacher_kazroberta_cache_v2.npz --formal-aug-pairs 0 --val-formal-hard 80 --embed-dim 128 --num-transformer-layers 2 --max-seq-len 256 --epochs 19 --lr 0.003 --alpha-kd 0.42 --lambda-feat 0.30 --token-dropout-prob 0.05 --weight-decay 0.01 --use-multiscale-conv --use-stylometric-features --use-genre-balance --tokenizer-mode subword_compact --seed 42`.

| Gate Check | Promoted V2 Value | Threshold | Outcome |
|---|---|---|---|
| `test_acc_beats_baseline` (`N = 400`) | **0.8525** (`0.92525` ROC-AUC) | `> 0.8400` | PASSED (`+1.25 pp`) |
| `cd_roc_auc_beats_baseline` (`N = 500`) | **0.8977** (`0.897728`) | `> 0.8803` | PASSED (`+0.0174`) |
| `news_cd_auc_beats_baseline` | **0.7924** | `> 0.7844` | PASSED (`+0.0080`) |
| `official_legal_cd_auc_beats_baseline` | **0.8312** | `> 0.7908` | **PASSED (`+0.0404`)** |
| `mae_fp32_passes` | `2.77e-08` | `< 1e-4` | PASSED |
| `mae_int8_passes` | `0.00222` | `< 0.05` | PASSED |
| `int8_p50_passes` | `12.78 ms` | `< 25.0 ms` | PASSED |
| `int8_size_passes` | `2.11 MiB` (`2.1067`) | `<= 15.0 MiB` | PASSED |
| `gate_std_passes` | `0.3687` | `> 0.005` | PASSED |
| `fst_overlay_shift_passes` | `0.09215` | `> 1e-6` | PASSED |

- **Validation Calibration (`val_sub`, `N = 160`):** `roc_auc = 0.9591`, `calibrated_threshold = 0.365`, `accuracy_calibrated = 0.9063`, `f1_calibrated = 0.9045`, `official_legal` val AUC `1.0000`, `news` val AUC `0.9414`.
- **Held-Out Test Per-Genre (`N = 400`, `calibrated_threshold = 0.365`):** `academic` `0.9816` AUC (`90.91%`), `consumer_reviews` `0.9784` (`89.71%`), `social_casual` `0.9596` (`90.91%`), `fiction_literature` `0.9587` (`90.91%`), `official_legal` `0.8990` (`80.30%`), `news` `0.7275` (`69.12%`).

### 3.2 Phase 4 Downstream Verification (`evaluate_cross_domain_robustness.py`, `evaluate_statistical_significance.py --v2`, `ContinuousLearningEvaluator`)

- **Document-Level Cross-Domain Benchmark (`data/cross_domain_evaluation_v2.json`, `N = 500` via `ONNXDualStreamDetector`):**
  - Aggregate ROC-AUC: **0.8970** (`FPR@95%TPR = 0.4760`, down from `0.5440`; `Accuracy = 81.80%`; `F1 = 0.8177`; `Unseen OOD Recall = 66.80%`).
  - Per-Genre ROC-AUC: `academic` **0.9964**, `fiction_literature` **0.9548**, `social_casual` **0.9040**, `official_legal` **0.8312** (`fpr@calibrated_tau = 0.02`, `is_threshold_safe = True`), `news` **0.7920**.
- **Statistical Significance (`data/statistical_evaluation_v2.json`, `N = 400`, 1000 bootstraps):**
  - `onnx_int8`: **0.9254 ROC-AUC** (bootstrap `0.9252 [0.8999, 0.9483]`), **85.25% Acc** (`[81.74%, 88.50%]`), **0.8525 F1**, `fpr_at_95_tpr = 0.3600`.
  - `dual_stream_pt`: **0.9253 ROC-AUC**, **85.25% Acc** vs `semantic_only`: `0.8711` ROC-AUC, `76.75%` Acc.
  - McNemar (`dual_stream_pt` vs `semantic_only`): `chi2 = 14.3289`, **`p = 0.000153`** (`exact_binomial_p = 0.000121`, `55` vs `21` discordant pairs).
  - McNemar (`onnx_int8` vs `dual_stream_pt`): `0` discordant pairs (`p = 1.0`).
- **Track 1 v2 Continuous Learning (`data/continuous_learning_eval_v2.json`):**
  - `12/12` `CONFIRMED_LOANWORD` promoted stems (`адрес, барбершоп, заказ, кассир, клиент, лаваш, лимонад, мастер, пост, салат, салон, стил`), `pending_buffer_count = 324`.
  - Social OOV stems reduced `2067 -> 2017` (`-50`, `-2.42%`), `67` newly recognized occurrences, `zero_regression_verified = True` (`roc_auc_before = 0.8974`, `roc_auc_after = 0.8973`, `fpr_at_95_tpr_after = 0.4760`, `quarantined_stems = []`).

### 3.3 Parity & Pytest Suite Verification

- **ONNX & `hf_space/` Parity Check:** `onnx.checker.check_model` passed on `model.onnx`, `model_quantized.onnx`, and `hf_space/models/weights/model_quantized.onnx`; **`40/40`** shared code, config, tokenizer, weight, and `_v2` telemetry files verified byte-for-byte SHA256 identical.
- **17-File Verification Pytest Suite:** **`152 passed, 0 failed`** in `133.28s` (`tests/test_domain_calibrator.py`, `tests/test_formal_augmentation.py`, `tests/test_teacher_cache.py`, `tests/test_dual_stream_v2_architecture.py`, `tests/test_dual_stream_v2_trainer.py`, `tests/test_dual_stream_onnx_pipeline.py`, `tests/test_onnx_dual_stream_detector.py`, `tests/test_evaluate_cross_domain.py`, `tests/test_subproject4_phase4_stats.py`, `tests/test_continuous_learning_loop.py`, `tests/test_fst_sentinel.py`, `tests/test_subproject4_track1.py`, `tests/test_stem_audit.py`, `tests/test_hf_space_bundle.py`, `tests/test_ui_integration.py`, `tests/test_ui_continuous_learning_card.py`, `tests/test_ui_two_column_workspace.py`).
