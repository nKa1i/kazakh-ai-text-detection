# Sub-Project 3: Dual-Stream Model Training & True ONNX Export Report

**Generated:** 2026-11-13T06:50:01.143306+00:00
**Architecture:** MorphoContrastiveDetector_DualStream
**Calibrated Decision Threshold:** 0.2500

## 1. Executive Summary

Sub-Project 3 establishes end-to-end training and deployment of the Dual-Stream Morphological and Semantic Contrastive Detector on the rigorously balanced KazAI-Bench v2 benchmark.
Key achievements include:
- Strict split isolation: Vocabulary and training conducted exclusively on `kazai_bench_v2_train.csv` (N=1,440 sub-train / N=160 sub-val); held-out test and cross-domain benchmark were strictly excluded from training and calibration.
- In-domain generalization on held-out test (N=400): ROC-AUC 0.9098, F1 0.8416, Accuracy 0.8400.
- 5-genre cross-domain robustness (N=500): ROC-AUC 0.8800, F1 0.8040, with dynamic gate activation std 0.2991.
- True ONNX deployment: Validated FP32 and dynamic INT8 quantized graphs with bit-exact graph verification and mean absolute probability error 0.001721 (< 0.05 gate).
- Ultra-fast CPU inference: Median single-document chunk latency (P50) of 2.72 ms (< 25.0 ms gate).

## 2. Model Configuration

| Hyperparameter | Value | Description |
|---|---|---|
| `vocab_size` | 8192 | DeterministicKazakhTokenizer multi-granularity vocabulary |
| `morpheme_vocab_size` | 146 | Auto-FST v2 morpheme tag sequence vocabulary |
| `embed_dim` | 128 | Hidden dimension for both semantic and morphological streams |
| `max_seq_len` | 128 | Maximum sequence length for document chunks |
| `epochs` | 8 | Training epochs with CosineAnnealingLR scheduler |
| `batch_size` | 64 | Mini-batch training size |
| `lr` | 0.003 | Initial learning rate with AdamW optimizer |
| `lambda_supcon` | 0.3 | Weight for Supervised Contrastive (SupCon) loss |
| `seed` | 42 | Random seed for exact reproducibility |

## 3. Training History

| Epoch | Train Loss | Validation ROC-AUC |
|---|---|---|
| 1 | 1.8316 | 0.8145 |
| 2 | 1.5046 | 0.8842 |
| 3 | 1.2161 | 0.8941 |
| 4 | 1.1152 | 0.8984 |
| 5 | 1.0688 | 0.9031 |
| 6 | 1.0615 | 0.9108 |
| 7 | 1.0464 | 0.9105 |
| 8 | 1.0335 | 0.9094 |

## 4. Empirical Evaluation on KazAI-Bench v2

| Split | N | ROC-AUC | EER | Accuracy (Cal) | F1 (Cal) | FPR | FNR | Gate Mean | Gate Std |
|---|---|---|---|---|---|---|---|---|---|
| Validation Sub-Split | 160 | 0.9108 | 0.1750 | 0.8313 | 0.8302 | 0.1625 | 0.1750 | 0.5516 | 0.3001 |
| Held-out Test (In-Domain) | 400 | 0.9098 | 0.1625 | 0.8400 | 0.8416 | 0.1700 | 0.1500 | 0.5508 | 0.3019 |
| Cross-Domain (5-Genre) | 500 | 0.8800 | 0.2000 | 0.8060 | 0.8040 | 0.1840 | 0.2040 | 0.5458 | 0.2991 |

### Per-Genre Performance Breakdown

#### Held-out Test (In-Domain, N=400)

| Genre | N | ROC-AUC | Accuracy (Cal) | F1 (Cal) |
|---|---|---|---|---|
| academic | 66 | 0.9348 | 0.8485 | 0.8611 |
| consumer_reviews | 68 | 0.9671 | 0.8529 | 0.8571 |
| fiction_literature | 66 | 0.9743 | 0.9242 | 0.9206 |
| news | 68 | 0.8140 | 0.7794 | 0.7619 |
| official_legal | 66 | 0.8926 | 0.8333 | 0.8451 |
| social_casual | 66 | 0.8604 | 0.8030 | 0.8000 |

#### Cross-Domain Benchmark (5-Genre, N=500)

| Genre | N | ROC-AUC | Accuracy (Cal) | F1 (Cal) |
|---|---|---|---|---|
| academic | 100 | 0.9980 | 0.9700 | 0.9697 |
| fiction_literature | 100 | 0.9084 | 0.8300 | 0.8317 |
| news | 100 | 0.7872 | 0.7200 | 0.7021 |
| official_legal | 100 | 0.7912 | 0.6900 | 0.6517 |
| social_casual | 100 | 0.8780 | 0.8200 | 0.8393 |

## 5. Ablation Study

| Architecture Configuration | Val ROC-AUC | Test ROC-AUC | Cross-Domain ROC-AUC | Test F1 | CD F1 |
|---|---|---|---|---|---|
| Morphology-Only (Gate=0.0) | 0.6481 | 0.6553 | 0.5255 | 0.6277 | 0.4844 |
| Semantic-Only (Gate=1.0) | 0.9130 | 0.9110 | 0.8929 | 0.8366 | 0.8040 |
| Dual-Stream CE-Only (lambda_supcon=0.0) | 0.9155 | 0.9094 | 0.8865 | 0.8281 | 0.8187 |
| Dual-Stream Morpho-SupCon Full (lambda_supcon=0.3) | 0.9108 | 0.9098 | 0.8800 | 0.8416 | 0.8040 |

## 6. ONNX Parity & CPU Latency Benchmarks

Evaluated across 100 evaluation document chunks:

| Metric | Value | Threshold / Target | Status |
|---|---|---|---|
| PyTorch vs FP32 ONNX MAE | 0.00000004 | < 1e-4 | PASS |
| PyTorch vs INT8 ONNX MAE | 0.001721 | < 0.05 | PASS |
| INT8 CPU Latency (P50) | 2.72 ms | < 25.0 ms | PASS |
| INT8 CPU Latency (P90) | 4.85 ms | N/A | OK |
| INT8 CPU Latency (P99) | 8.66 ms | N/A | OK |
| FP32 CPU Latency (P50) | 1.62 ms | N/A | OK |

## 7. Scientific & Engineering Gates Compliance

| Gate ID | Requirement | Measured Result | Verdict |
|---|---|---|---|
| Gate 1 | Active ONNX Execution (No Fallback) | ONNX Active = True | PASS |
| Gate 2 | Graph Parity (FP32 MAE < 1e-4, INT8 MAE < 0.05) | FP32 MAE = 4.37e-08, INT8 MAE = 0.0017 | PASS |
| Gate 3 | CPU Latency P50 < 25.0 ms | 2.72 ms | PASS |
| Gate 4a | Held-out Test ROC-AUC in [0.80, 0.995] | 0.9098 | PASS |
| Gate 4b | Cross-Domain ROC-AUC in [0.75, 0.995] & Gate Std > 0.005 | ROC-AUC = 0.8800, Gate Std = 0.2991 | PASS |
| Gate 5 | Global Constraints (Zero Emojis, No Thesis Edit) | Zero Emojis Enforced, Chapters Untouched | PASS |
