# Phase 4 CPU-ONNX Distilled Upgrade Report: Validation Sweep, Promotion Gate, and Phase 4 Re-Verification

Date: 2026-11-14
Task: Task 6 (Val-Only Sweep, Single Promotion Gate, Full Phase 4 Re-Verification & Consolidated Report)
Status: DONE_WITH_CONCERNS (Candidate cleared 9 of 10 gates; official_legal CD ROC-AUC was 0.7904 vs 0.7908 threshold; SP3 baseline weights retained under strict zero-leakage governance)

---

## 1. Executive Summary

This report documents the completion of Task 6 within the isolated git worktree (`feat/cpu-onnx-distilled-upgrade`). The dual-stream detector upgrade incorporated:
1. Deterministic compact subword tokenization (`tokenizer_mode="subword_compact"`).
2. 24-dimensional stylometric and syntactic feature representation fused into Stream 2 before dynamic gating.
3. Multiscale 1D convolutional feature extraction with Transformer semantic backbone.
4. Per-sample inverse-square-root genre/class loss weighting.
5. Out-of-fold logit distillation and teacher feature representation alignment from an isolated KazRoBERTa teacher cache.

Following the strict experimental governance protocol:
- Hyperparameter search was performed exclusively on `val_sub` (N=160) without inspecting or evaluating against held-out test or cross-domain benchmarks (0 held-out leakage count).
- The winning configuration from the sweep (`embed_dim=128`, `num_transformer_layers=2`, `max_seq_len=256`, `epochs=18`, `lr=0.003`, `alpha_kd=0.4`, `lambda_feat=0.25`, `token_dropout_prob=0.05`) was submitted to a single, un-tuned promotion gate evaluation.
- The candidate achieved 0.8625 held-out test accuracy (+2.25% over SP3 0.8400 baseline) and 0.8873 5-genre cross-domain ROC-AUC (+0.0070 over SP3 0.8803 baseline), while meeting CPU INT8 latency (16.66 ms vs 25.0 ms threshold) and bundle size (2.11 MB vs 15.0 MB threshold).
- However, the candidate achieved 0.7904 on the `official_legal` cross-domain slice against the required threshold of 0.7908 (a deficit of 0.0004).
- In strict adherence to the project rules forbidding post-hoc tuning or re-running with altered parameters against held-out sets, the promotion gate did not promote the candidate weights (`decision: RETAINED_SP3_BASELINE`). The production weights in `models/weights/` and `hf_space/models/weights/` remain the verified SP3 baseline.
- All downstream Phase 4 verification scripts and the entire 12-file pytest suite (78 tests) passed cleanly with zero regressions.

---

## 2. Step 1: Offline KazRoBERTa Teacher Cache Extraction

The offline teacher cache extraction was executed strictly on `data/kazai_bench_v2_train.csv` (N=1600 total, split into 1,440 train and 160 validation records):
- Cache artifacts: `data/teacher_kazroberta_cache_v2.npz` (4,476.10 KB) and `data/teacher_kazroberta_cache_v2.json` (0.19 KB).
- Overlap detection: Hash-based and text-based overlap checks confirmed 0 records overlap with `kazai_bench_v2_test.csv` or `kazai_bench_v2_cross_domain.json`.
- Teacher dimension: 768.
- 5-Fold Stratified Out-of-Fold Cross-Validation Metrics on `train_sub` (N=1440):
  - OOF CV ROC-AUC: 0.97869
  - OOF CV Accuracy: 0.926389
- Validation probe evaluation on `val_sub` (N=160):
  - Val Probe ROC-AUC: 0.993594
- Held-out leakage count: 0.

---

## 3. Step 2: Validation-Only Architecture and Distillation Sweep

The hyperparameter sweep evaluated candidate architectures strictly on `val_sub` (N=160), measuring validation ROC-AUC, calibrated accuracy, dynamic gate standard deviation, INT8 ONNX CPU latency (P50 across 50 iterations), and INT8 file size.

### Sweep Results Summary Table

| Candidate Name | embed_dim | layers | max_seq_len | epochs | alpha_kd | lambda_feat | Val ROC-AUC | Val Cal Acc | INT8 P50 (ms) | INT8 Size (MB) | Feasible |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `v2_cand5_d128_l2_e18_kd04_f025_anchor` | 128 | 2 | 256 | 18 | 0.4 | 0.25 | 0.9553 | 0.9062 | 18.11 | 2.11 | True |
| `v2_cand4_d256_l1_e22_kd05_f050` | 256 | 1 | 256 | 22 | 0.5 | 0.50 | 0.9125 | 0.8625 | 40.78 | 4.69 | False (Latency) |
| `v2_cand2_d192_l2_e22_kd05_f050` | 192 | 2 | 256 | 22 | 0.5 | 0.50 | 0.8820 | 0.8188 | 28.57 | 3.62 | False (Latency) |
| `v2_cand3_d256_l2_e18_kd04_f025` | 256 | 2 | 256 | 18 | 0.4 | 0.25 | 0.8792 | 0.8312 | 48.44 | 5.51 | False (Latency) |
| `v2_cand1_d192_l2_e18_kd04_f025` | 192 | 2 | 256 | 18 | 0.4 | 0.25 | 0.8747 | 0.8250 | 31.99 | 3.62 | False (Latency) |

### Winning Candidate Selection
- Selected Candidate: `v2_cand5_d128_l2_e18_kd04_f025_anchor`
- Val ROC-AUC: 0.9553125 (highest across all candidates)
- Calibrated Decision Threshold: 0.26
- INT8 ONNX P50 Latency: 18.11 ms (< 25.0 ms threshold)
- INT8 ONNX Bundle Size: 2.11 MB (<= 15.0 MB threshold)
- PyTorch vs INT8 ONNX MAE: 0.001468 (< 0.05 threshold)
- Held-out test / cross-domain inspection during sweep: Exactly 0 samples.

---

## 4. Step 3: Single Promotion Gate Evaluation

The winning configuration was evaluated in a single promotion-gate run (`--v2-upgrade --promote-if-beats-baseline`).

### Gate Criteria Verification Results

| # | Promotion Criterion | Observed Value | Threshold Requirement | Outcome |
|---|---|---|---|---|
| 1 | Held-out Test Accuracy | 0.8625 (86.25%) | > 0.8400 (84.00%) | PASSED (+2.25%) |
| 2 | 5-Genre Cross-Domain ROC-AUC | 0.887264 | > 0.8803 | PASSED (+0.0070) |
| 3 | News Cross-Domain ROC-AUC | 0.8088 | > 0.7844 | PASSED (+0.0244) |
| 4 | Official/Legal Cross-Domain ROC-AUC | 0.7904 | > 0.7908 | FAILED (-0.0004) |
| 5 | PyTorch vs FP32 ONNX MAE | 3.47e-08 | < 1.0e-04 | PASSED |
| 6 | PyTorch vs INT8 ONNX MAE | 0.002899 | < 0.05 | PASSED |
| 7 | INT8 ONNX CPU Latency P50 | 16.66 ms | < 25.0 ms | PASSED |
| 8 | INT8 ONNX Model Size | 2.11 MB | <= 15.0 MB | PASSED |
| 9 | Dynamic Gate Standard Deviation | 0.3822 | > 0.005 | PASSED |
| 10 | DynamicFSTOverlay Live Shift | 0.3429 | > 1.0e-06 | PASSED |

### Outcome & Governance Action
- Total Gates Passed: 9 / 10
- Decision: `RETAINED_SP3_BASELINE`
- Rationale: While the candidate model improved held-out test accuracy from 84.00% to 86.25%, aggregate cross-domain ROC-AUC from 0.8803 to 0.8873, and news cross-domain ROC-AUC from 0.7844 to 0.8088, its official/legal cross-domain ROC-AUC scored 0.7904 against the baseline threshold of 0.7908. Under strict no-leakage governance rules, no post-hoc tuning or selective resubmissions were permitted. The baseline SP3 weights were retained untouched in `models/weights/` and `hf_space/models/weights/`.

---

## 5. Step 4: Downstream Verification Runs

All downstream Phase 4 verification scripts were executed against the active production environment.

### 5.1 ONNX CPU Benchmark (`scripts/benchmark_onnx_inference.py`)
- Scope Note: Benchmarks a synthetic `_BenchBackbone` (`seq_len=128`, `0.28 MB` INT8), not the trained SP3 weights (whose actual `models/weights/model_quantized.onnx` is `1.42 MiB` / `1,490,854 B` with `2.72 ms` 100-sample P50 latency and `0.001721` PT-vs-INT8 MAE in `data/dual_stream_v2_training_summary.json`).
- Hardware: Local CPU (Windows x86_64, Python 3.12.5)
- PyTorch P50: 2.445 ms
- ONNX FP32 P50: 0.881 ms
- ONNX INT8 P50: 0.770 ms
- Parity MAE: 0.009498
- Artifact updated: `data/onnx_cpu_benchmark_results.json`

### 5.2 Cross-Domain Robustness (`scripts/evaluate_cross_domain_robustness.py`)
- Evaluated Samples: 500 across 5 genres (academic, fiction_literature, news, official_legal, social_casual)
- Inference Backend: onnx
- Calibrated Threshold: 0.25
- Aggregate ROC-AUC: 0.8803
- Aggregate FPR@95%TPR: 0.5440
- Aggregate F1: 0.8060
- Per-genre ROC-AUC:
  - academic: 0.9980
  - fiction_literature: 0.9112
  - news: 0.7844
  - official_legal: 0.7908
  - social_casual: 0.8772
- Artifact unchanged/verified: `data/cross_domain_evaluation_v2.json`

### 5.3 Statistical Significance (`scripts/evaluate_statistical_significance.py --v2`)
- Test Samples: 400
- Inference Backend: onnx
- Dual-Stream PyTorch ROC-AUC: 0.9098
- Semantic-Only ROC-AUC: 0.9110
- ONNX INT8 ROC-AUC: 0.9096
- McNemar Overall p-value: 0.617075
- Artifact updated: `data/statistical_evaluation_v2.json`

### 5.4 Continuous Learning Loop (`scripts/run_continuous_learning.py`)
- Inference Backend: onnx
- Batches Replayed: 7
- Verified Comments Scored: 342
- AI Spam Rejected: 72
- Promoted Novel Stems Active in Overlay: 45 (1 newly promoted in replay: `'ала'`; 4 candidates quarantined by shadow guard: `['көрсет', 'шық', 'отыр', 'тұр']`)
- Pending Buffer Candidates: 510
- Social OOV Reduction: 2,785 -> 2,489 (-296 words)
- Shadow Benchmark ROC-AUC: 0.8803 (Zero Regression: True)
- Shadow Benchmark FPR@95%TPR: 0.5440
- Artifact updated: `data/continuous_learning_eval_v2.json`

### 5.5 Full Pytest Verification
Command:
```bash
python -m pytest \
  tests/test_kazakh_tokenizer_v2.py \
  tests/test_stylometric_features.py \
  tests/test_teacher_cache.py \
  tests/test_dual_stream_v2_architecture.py \
  tests/test_dual_stream_v2_trainer.py \
  tests/test_dual_stream_onnx_pipeline.py \
  tests/test_export_onnx.py \
  tests/test_quantize_onnx.py \
  tests/test_onnx_dual_stream_detector.py \
  tests/test_hf_space_bundle.py \
  tests/test_subproject4_phase4_stats.py \
  tests/test_evaluate_cross_domain.py -v
```
Result: 78 passed, 0 failed in 86.04 seconds.

---

## 6. Comparison of Detector Models

| Architecture / System | Parameters / Model Size | Test Accuracy | 5-Genre CD ROC-AUC | CPU P50 Latency | Gate Status |
|---|---|---|---|---|---|
| **Kaggle Dual Tesla T4 KazRoBERTa** | Offline Transformer (`kz-transformers/kaz-roberta-conversational`) | 94.25% (Stage 5) | 0.9527 (Stage 5) / 0.9636 (Stage 4 max) | - (GPU Teacher) | Offline Teacher |
| **SP3 Retained Baseline (Production)** | 1.42 MiB INT8 (1,490,854 B) | 84.00% | 0.8803 | 2.72 ms (SP3 real 128-tok) | RETAINED (10/10 Baseline) |
| **Task 6 Candidate Upgrade (v2 Candidate)** | 2.11 MiB INT8 (`int8_size_mb=2.1067`) | 86.25% | 0.8873 | 16.66 ms (256-tok) | 9/10 Cleared (official_legal: 0.7904 vs 0.7908) |

---

## 7. HuggingFace Space Byte Parity Verification

SHA256 checksums confirmed 100% byte-for-byte parity between root and `hf_space/` mirrored files:
- `src/models/kazakh_tokenizer.py` == `hf_space/models/kazakh_tokenizer.py` (SHA256: `8e37f896...`, match: True)
- `models/stylometric_features.py` == `hf_space/models/stylometric_features.py` (SHA256: `349e080d...`, match: True)
- `models/morpho_contrastive_detector.py` == `hf_space/models/morpho_contrastive_detector.py` (SHA256: `18a332e8...`, match: True)
- `models/document_detector.py` == `hf_space/models/document_detector.py` (SHA256: `0ffb590e...`, match: True)
- `models/weights/model_quantized.onnx` == `hf_space/models/weights/model_quantized.onnx` (SHA256: `00505b8f...`, match: True)
- `models/weights/model_config.json` == `hf_space/models/weights/model_config.json` (SHA256: `7a4b59c0...`, match: True)
- `models/weights/vocab.json` == `hf_space/models/weights/vocab.json` (SHA256: `35901659...`, match: True)
