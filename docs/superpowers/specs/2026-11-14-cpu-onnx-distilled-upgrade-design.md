# CPU ONNX Dual-Stream Distilled Model Upgrade Design (Improvement 3)

**Date:** 2026-11-14  
**Status:** Proposed Design (Approved Option 1)  
**Target Branch / Scope:** Improvement 3 (`Option A Improvements`) in `kazakh-ai-text-detection`  
**Hard Constraints:** Zero leakage from `data/kazai_bench_v2_test.csv` or `data/kazai_bench_v2_cross_domain.json`; pure `onnxruntime` + Python/NumPy inference runtime in `hf_space/` (no `torch` or `transformers` dependencies); CPU chunk P50 latency `< 25.0 ms`; quantized ONNX bundle `<= ~15 MB`; zero edits to `thesis/chapters/` or `aist2026/`; zero decorative emojis; live `DynamicFSTOverlay` hot-reload sensitivity preserved; full byte-for-byte parity with `hf_space/`.

---

## 1. Root-Cause Diagnosis

Inspection of the Stage 1–5 Kaggle ablation log (`data/kaggle_dual_stream_v2/kazakh-gpu-runner-nb.log`), ablation metrics (`data/kaggle_dual_stream_v2/kazai_bench_v2_5stage_ablation.json`), active SP3 student artifacts (`data/dual_stream_v2_training_summary.json`), and scratch KD run (`data/distillation_ablation_v2.json`) established why the deployed CPU ONNX model (`1,490,854` bytes, `84.00%` held-out Test Acc / `0.9096` ROC-AUC / `0.8803` 5-genre Cross-Domain ROC-AUC) trails Kaggle `KazRoBERTa` Stage 5 (`94.25%` Test Acc / `0.9823` ROC-AUC; Stage 4 `0.9636` Cross-Domain ROC-AUC):

1. **Kaggle Stage 5 ONNX Export Skipped & Transformer Runtime Mismatch:**
   - `kaggle_runner/kernels/dual_stream_trainer/kernel.py` failed to export Stage 5 because `onnxscript` was absent in the Kaggle image (`ONNX export skipped: No module named 'onnxscript'`).
   - Even if exported, `kz-transformers/kaz-roberta-conversational` (`6` RoBERTa layers, `hidden_size=768`, `vocab_size=52000`, `334 MB` FP32 safetensors) would produce an ~`85–110 MB` INT8 ONNX model and require a BPE runtime stack incompatible with the `< 25 ms/chunk` and `<= ~15 MB` HF Spaces Free CPU target.
2. **Severe Word Truncation in `DeterministicKazakhTokenizer`:**
   - `src/models/kazakh_tokenizer.py` currently expands every word `w` into up to four sequence tokens (`w`, `w[-3:]$`, `w[-4:]$`, and bigram `w_i_w_{i+1}`). At `max_seq_len = 128`, documents are truncated after ~30–35 words, discarding the remainder of `kazai_bench_v2` chunks (`train` p90 length = `61` words, max = `296`; `DocumentDetector` chunk size `max_words = 200`).
3. **Under-Parameterized Semantic Stream & Missing Subword / Stylometric Inductive Bias:**
   - `ContextualSemanticBackbone` (`src/models/contextual_backbone.py`) is a scratch `128-D` `Embedding(8192, 128) + Conv1d(k=3) + Attn/MeanPool` network trained from random initialization on `1,440` imbalanced rows (`social_casual=46`, `official_legal=190`, `consumer_reviews=276`, `academic=362`, `fiction_literature=362`, `news=364`).
   - Rare and morphologically rich tokens fall back to colliding `zlib.crc32` hashes, while `MorphemeEncoder` alone reaches only `0.6553` Test / `0.5255` Cross-Domain ROC-AUC (with Semantic-Only Gate=1.0 reaching `0.8929` cross-domain AUC vs `0.8800` for Full Dual-Stream), leaving `news` (`0.7844` AUC) and `official_legal` (`0.7908` AUC) weakest.
4. **Saturated In-Sample Teacher Probabilities:**
   - `data/kaggle_dual_stream_v2/teacher_logits_v2.json` stores post-softmax probabilities evaluated on the same training data, with `1,582 / 1,600` scores compressed outside `[0.05, 0.95]`. Re-softening `log([1-p, p]) / T_kd` into the `35`-word truncated `Conv1d(128)` bottleneck in `data/distillation_ablation_v2.json` dropped Test Acc from `84.00%` to `83.00%` and Cross-Domain AUC from `0.8800` to `0.8701`.

---

## 2. Architecture & Design

### Section 2.1: Offline `KazRoBERTa` Representation & Unbiased OOF Logit Extraction (`kazai_bench_v2_train.csv` Only)

1. **Leakage-Guarded Offline Extractor (`src/models/teacher_cache.py` & `scripts/extract_teacher_cache.py`):**
   - Loads locally cached `kz-transformers/kaz-roberta-conversational` (`6` layers, `hidden_size=768`, `max_position_embeddings=514`) on CPU strictly for offline training preparation (zero HF/PyTorch dependencies shipped to `hf_space/`).
   - Enforces path and SHA-256 record-hash isolation checks rejecting any overlap with `data/kazai_bench_v2_test.csv` or `data/kazai_bench_v2_cross_domain.json`.
   - Splits `data/kazai_bench_v2_train.csv` via deterministic `stratified_train_val_split(..., val_ratio=0.10, seed=42)` into `train_sub` (`N = 1,440`) and `val_sub` (`N = 160`).
2. **`768-D` Contextual Teacher Representations (Feature-Space KD Target):**
   - Extracts frozen `KazRoBERTa` pooled representations (attention-masked mean pool concatenated/blended or last-hidden `[CLS]`/`mean` projection into normalized `768-D` vectors) at `max_length = 256` across `train_sub` (`1,440`) and `val_sub` (`160`), caching them on disk (e.g., `data/teacher_kazroberta_cache_v2.npz` + `data/teacher_kazroberta_cache_v2.json`) so rapid student architecture sweeps on `val_sub` run in seconds.
3. **Unbiased Out-of-Fold Pre-Softmax Soft Logits (Logit-Space KD Target):**
   - Runs 5-fold stratified cross-validation strictly within `train_sub` (`1,440` rows): on each fold, fits a regularized teacher classifier/probe over `KazRoBERTa` embeddings + `24-D` stylometric features on 4 folds and generates uncalibrated/calibrated **pre-softmax logits** `[z_0, z_1]` on the held-out fold (with `val_sub` teacher diagnostics predicted strictly by the fold ensemble, never fitting on `val_sub` labels).
   - Provides genuine ambiguity calibration (`z_1 - z_0`) on hard `news` and `official_legal` documents alongside optional logit-unpacked comparison against `teacher_logits_v2.json`.

### Section 2.2: Compact Subword Tokenizer & Dual-Stream Hybrid ONNX Architecture

1. **Compact Deterministic Subword Tokenizer (`DeterministicKazakhTokenizer` v2 in `src/models/kazakh_tokenizer.py`, synced to `hf_space/models/kazakh_tokenizer.py`):**
   - Retains the class name, `.save()`, and backward-compatible `.load()` for existing v1 `vocab.json` payloads.
   - Adds `"tokenizer_mode": "subword_compact"` trained strictly on `train_sub`: builds deterministic frequent whole words + BPE-like/greedy longest-match subword morpheme pieces (`vocab_size ~ 8192–12000`) plus deterministic character `3/4`-gram piece fallback and per-piece `zlib.crc32` hashing for rare characters/tokens instead of collapsing full unseen agglutinative words into a single hash bucket.
   - Drops inline `4x` token expansion and raises default chunk `max_seq_len` from `128` to `256`, covering full `~150–200`-word chunks without dropping document tails while using pure Python stdlib + NumPy at inference.
2. **Pure-Python Stylometric & Morphological Feature Extractor (`models/stylometric_features.py`, synced to `hf_space/models/stylometric_features.py`):**
   - Computes a deterministic `24-D` (`FEATURE_DIM = 24`) float32 vector in pure Python + NumPy (`< 1 ms` per chunk) from existing bundled infrastructure and lightweight text statistics:
     - Core axes from `GeneratorPatternProber` (`chain_len_entropy`, `chain_len_variance`, `copula_ratio`, `synthetic_verb_ratio`, `discourse_rigidity_score`, `sov_compliance_score`, `loan_assimilation_score`, `lexical_ttr`, `burstiness`), computed safely using the live `DynamicFSTOverlay` instance so discovered-stem hot-reloading flows through both `morph_ids` and structural FST ratios.
     - Complementary genre/domain-robust stylometrics: mean word length, word-length std, long-word ratio (`>= 10` chars), sentence-length mean and std, comma/colon/dash/quote/question/exclamation punctuation rates, uppercase ratio, digit ratio, Kazakh extended-Cyrillic character ratio (`әіңғүұқөһ`), Russian-only/Latin character ratio, and chunk log word count.
   - Standardized strictly via `train_sub` mean and floor-guarded std (`>= 1e-4`), persisted inside `model_config.json` (`ling_feat_mean`, `ling_feat_std`, `ling_feat_dim`).
3. **Upgraded Stream 1 (`ContextualSemanticBackbone` v2 in `src/models/contextual_backbone.py`):**
   - Preserves `BackboneOutput(last_hidden_state=...)` and `MorphoContrastiveDetector(roberta_model=backbone, ...)` outer tensor names (`roberta.*`, `morph_encoder.*`, `gate_fc.*`, `classifier.*`, `projection_head.*`), maintaining compatibility with `src/audit/artifact_verifier.py` (`MorphoContrastiveDetector_DualStream`), `SupConLoss`, and `GateOverrideWrapper`.
   - Replaces single `Conv1d(k=3)` with:
     - Token + clamped positional embeddings (`embed_dim = 192` or `256` tuned strictly on `val_sub`).
     - Residual multi-scale 1D convolutions (`kernel_size=3` and `kernel_size=5`) + LayerNorm.
     - `2`-layer compact Pre-LN Transformer Encoder (`nhead=4`, `dim_feedforward = 2 * embed_dim`, dropout `0.15`).
     - Masked Attention + Mean + Max pooling projected into `h_sem in R^{B, embed_dim}`.
   - Includes an auxiliary training-only linear/MLP head `teacher_proj(h_sem) -> 768` used for `KazRoBERTa` feature-alignment loss and cleanly excluded from the exported ONNX graph.
4. **Upgraded Stream 2 (`MorphemeEncoder` + `ling_feats` Fusion in `models/morpho_contrastive_detector.py` & `models/export_onnx.py`):**
   - Keeps `MorphemeEncoder` processing `morph_ids` (`MorphemeTokenizer` backed by live `DynamicFSTOverlay`), guaranteeing that live stem additions in `ContinuousLearningEvaluator` dynamically shift `gate_weight` and `ai_probability` in ONNX.
   - Fuses standardized `ling_feats` via `ling_encoder: Linear(24, embed_dim) -> LayerNorm -> GELU` with `h_morph` (residual/projection before `gate_fc([h_sem; h_morph_fused])`), defaulting safely to zeros if legacy 3-argument callers omit `ling_feats`.
   - `GateOverrideWrapper(model, 1.0)` continues isolating pure Semantic Stream 1 (`h_sem`) cleanly for paired McNemar ablation comparisons against the full Dual-Stream network.
5. **`ONNXDualStreamDetector` & `hf_space/` Bundle Sync (`models/document_detector.py`):**
   - Extracts `ling_feats` using `self.morpheme_tokenizer.fst` when the loaded ONNX graph declares `"ling_feats"` in `self.session.get_inputs()` (backward compatible with legacy 3-input ONNX models and mock sessions).
   - Maintains exact byte-for-byte sync between root (`models/document_detector.py`, `models/morpho_contrastive_detector.py`, `models/stylometric_features.py`, `src/models/kazakh_tokenizer.py`, `models/weights/{model_quantized.onnx, model_config.json, vocab.json}`) and `hf_space/` (`hf_space/models/...`).

### Section 2.3: Training Recipe, Split-Isolated Sweep & Promotion Gate

1. **Genre-Balanced Composite Objective (`src/models/dual_stream_trainer.py`):**
   - Computes inverse-sqrt `(domain, label)` training sample weights strictly on `train_sub` (`1,440` rows) to prevent under-represented genres (`social_casual=46`, `official_legal=190`) from being dominated by `news`/`academic`/`fiction_literature`, combined with word/token dropout regularization and `CosineAnnealingLR` (`15–25` epochs, best checkpoint selected strictly by `val_sub` ROC-AUC).
   - Optimizes:
     $$L = (1 - \alpha_{\text{kd}}) L_{\text{CE}} + \alpha_{\text{kd}} T^2 \operatorname{KL}\!\left(\sigma(z_{\text{student}} / T) \,\|\, \sigma(z_{\text{teacher\_oof}} / T)\right) + \lambda_{\text{feat}} \left[ (1 - \cos(W_{\text{proj}}(h_{\text{sem}}), h_{\text{teacher}})) + \operatorname{SmoothL1}(W_{\text{proj}}(h_{\text{sem}}), h_{\text{teacher}}) \right] + \lambda_{\text{supcon}} L_{\text{SupCon}}$$
2. **Threshold Calibration & Test Compatibility:**
   - Calibrates Youden's J threshold `calibrated_threshold` strictly on `val_sub` (`[0.25, 0.75]` or `[0.20, 0.80]`), persisting the exact selected `calibrated_threshold` and `ling_feat` stats in `model_config.json`.
   - Updates hardcoded `0.25` / `max_seq_len == 128` / `3-input session.run` assertions in `tests/test_subproject4_phase4_stats.py` and `tests/test_dual_stream_onnx_pipeline.py` to read active `model_config.json` metadata cleanly (while preserving unit tests exercising explicit `0.25` override behavior).
3. **Validation-Only Sweep, Strict Promotion Gate & Post-Promotion Re-Verification:**
   - **Step A (Val-Only Architecture/KD Sweep):** Evaluate `embed_dim` (`192` vs `256`), `subword_compact`, `ling_feats` inclusion, genre weighting, and KD weights (`alpha_kd`, `lambda_feat`, `T`) strictly on `val_sub` (`N = 160`) + ONNX INT8 CPU latency & size checks (`< 25.0 ms` P50, `<= 15 MB`).
   - **Step B (Promotion Gate vs SP3 Baseline):** Evaluate only the `val_sub`-selected candidate checkpoint once against retained SP3 (`84.00%` Test Acc / `0.9096` Test ROC-AUC / `0.8803` Cross-Domain ROC-AUC; `news = 0.7844`, `official_legal = 0.7908`). Promote new weights into `models/weights/` and `hf_space/models/weights/` **only if all gates pass**:
     - Held-out Test Accuracy `> 84.00%`
     - 5-Genre Cross-Domain ROC-AUC `> 0.8803` (with gains on weak genres `news` and `official_legal`)
     - ONNX Parity: PyTorch vs FP32 `MAE < 1e-4`; PyTorch vs INT8 `MAE < 0.05`
     - CPU Efficiency: INT8 P50 chunk latency `< 25.0 ms`; INT8 `.onnx` `<= 15 MB`
     - Adaptive Gating & Continuous Learning: `gate_std > 0.005`; live `DynamicFSTOverlay` stem injection alters ONNX output.
   - **Step C (Phase 4 & Full Suite Verification):** After any promotion, re-run `scripts/benchmark_onnx_inference.py`, `scripts/evaluate_cross_domain_robustness.py`, `scripts/evaluate_statistical_significance.py --v2`, `scripts/run_continuous_learning.py`, full `pytest` across unit/HF/Phase-4 suites, and publish a consolidated report in `docs/reports/`.
