# Kaggle Dual-T4 5-Stage KazRoBERTa Ablation & Distillation Report

- **Generated:** 2026-11-13
- **Kaggle Kernel:** `dauletanekesh/kazakh-gpu-runner-nb` (Version 28, `KernelWorkerStatus.COMPLETE`)
- **Hardware:** Kaggle Dual Tesla T4 (`NvidiaTeslaT4`, CUDA `count=2`, single-device execution for deterministic SupCon batches)
- **Backbone:** `kz-transformers/kaz-roberta-conversational` (`transformers >= 5.0` compatible `_tokenize_batch`, `max_length=128`, 3 epochs, `batch_size=32`, `lr=2e-5`)
- **Dataset Splits:** Embedded `KazAI-Bench v2` (`train_split=1,440`, `val_split=160`, held-out `test=400`, 5-genre `cross_domain=500`)
- **Source Artifact:** `data/kaggle_dual_stream_v2/kazai_bench_v2_5stage_ablation.json`

## 1. 5-Stage KazRoBERTa Ablation Results

| Stage Configuration | Stream-2 Morph | `lambda_supcon` | FST Text Flatten | Test ROC-AUC | Test F1 | Test Acc | Test EER | CD ROC-AUC | CD F1 | CD Acc | Gate Mean | Gate Std |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 1: KazRoBERTa Pure | No | 0.0 | No | 0.9789 | 0.8973 | 0.9050 | 0.0700 | 0.9560 | 0.8711 | 0.8840 | 1.0000 | 0.0000 |
| Stage 2: KazRoBERTa + Hybrid FST | No | 0.0 | Yes | 0.7532 | 0.4648 | 0.6200 | 0.3275 | 0.7055 | 0.4229 | 0.5960 | 1.0000 | 0.0000 |
| Stage 3: Single-Stream KazRoBERTa + SupCon | No | 0.5 | No | **0.9826** | 0.9327 | 0.9325 | 0.0700 | 0.9555 | **0.9043** | 0.9060 | 1.0000 | 0.0000 |
| Stage 4: Dual-Stream KazRoBERTa + MorphemeEncoder (CE-Only) | Yes | 0.0 | No | 0.9789 | 0.9333 | 0.9350 | **0.0675** | **0.9636** | 0.9034 | **0.9080** | 0.5241 | 0.1127 |
| Stage 5: Morpho-SupCon KazRoBERTa Full Dual-Stream | Yes | 0.5 | No | 0.9823 | **0.9406** | **0.9425** | **0.0675** | 0.9527 | 0.8860 | 0.8940 | 0.5105 | 0.1238 |

## 2. McNemar Significance Tests (`N = 400` Held-Out Test Set)

| Comparison | `b` (First Only Right) | `c` (Second Only Right) | Edwards Chi-Squared | `p`-value | Significant (`alpha = 0.05`) |
| --- | :---: | :---: | :---: | :---: | :---: |
| Stage 5 (Morpho-SupCon Dual-Stream) vs Stage 1 (KazRoBERTa Pure) | 16 | 1 | 11.5294 | **0.000685** | **Yes** (`p < 0.001`) |
| Stage 5 (Morpho-SupCon Dual-Stream) vs Stage 4 (Dual-Stream CE-Only) | 6 | 3 | 0.4444 | 0.504985 | No |

## 3. Empirical Analysis

1. **Dual-Stream vs Naive Text Flattening (Stage 5 vs Stage 2):** Flattening input text into `<ROOT>` and affix markers (Stage 2) fragments `KazRoBERTa` BPE subword tokenization and collapses test ROC-AUC from `0.9789` to `0.7532` (test accuracy `0.9050 -> 0.6200`). Keeping clean raw text in Stream 1 (`KazRoBERTa`) while routing FST morpheme tags through a parallel `MorphemeEncoder` in Stream 2 avoids subword corruption and reaches `0.9425` test accuracy (`+32.25` percentage points over Stage 2).
2. **Full Dual-Stream + SupCon vs Pure KazRoBERTa (Stage 5 vs Stage 1):** Adding Stream-2 morphology and Supervised Contrastive loss increases held-out test accuracy from `0.9050` to `0.9425` (`+3.75` pp) and test F1 from `0.8973` to `0.9406` (`+4.33` pp), with strongly significant McNemar gain (`b=16, c=1, chi2=11.5294, p=0.000685`). Dynamic context gate statistics (`mean = 0.5105, std = 0.1238`) confirm active per-sample fusion between semantic and morphological streams.
3. **Cross-Domain vs In-Domain Trade-Off (Stage 4 vs Stage 5):** Stage 4 (Dual-Stream CE-Only) achieves the highest 5-genre cross-domain ROC-AUC (`0.9636`) and accuracy (`0.9080`), while Stage 5 achieves the highest in-domain test F1 (`0.9406`) and accuracy (`0.9425`).

## 4. Teacher-Logit Distillation A/B Check on CPU Student

Kaggle Stage 5 exported `data/kaggle_dual_stream_v2/teacher_logits_v2.json` containing soft probabilities for all `1,600` rows of `data/kazai_bench_v2_train.csv` (strictly excluding `kazai_bench_v2_test.csv` and `kazai_bench_v2_cross_domain.json`). Running an isolated scratch training trial of the lightweight CPU Dual-Stream student (`python scripts/train_and_export_dual_stream_onnx.py --distill-ab --teacher-logits data/kaggle_dual_stream_v2/teacher_logits_v2.json --distill-ab-output data/distillation_ablation_v2.json`, archived in `data/distillation_ablation_v2.json` with `retained_weights_modified = False`) yielded:

| CPU Student Variant | Calibrated Threshold (`tau`) | Test ROC-AUC (`N=400`) | Test Acc | Test F1 | Test Human FP Rate | Cross-Domain ROC-AUC (`N=500`) | Cross-Domain Acc | Cross-Domain F1 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Non-Distilled Student (SP3 PyTorch Ref) | 0.2500 | 0.9098 | **0.8400** | **0.8400** (macro) / **0.8416** (bin) | **0.1700** | 0.8800 | **0.8060** | **0.8060** (macro) / **0.8040** (bin) |
| Baseline Retained ONNX (INT8 Active Doc-Level) | 0.2500 | 0.9096 | **0.8400** | **0.8400** (macro) / **0.8416** (bin) | **0.1700** | **0.8803** | **0.8060** | **0.8060** (macro) |
| Stage-5 Teacher-Distilled Student (Scratch Trial) | 0.5450 | **0.9102** | 0.8300 | 0.8300 (macro) / 0.8325 (bin) | 0.1850 | 0.8701 | 0.7940 | 0.7940 (macro) / 0.7960 (bin) |

Decision: Retained the baseline Sub-Project 3 student weights (`models/weights/model_quantized.onnx`, `tau = 0.2500`), because teacher distillation improved in-domain PyTorch test ROC-AUC by only `+0.0004` (`0.9102` vs `0.9098`; `+0.0006` vs ONNX INT8 `0.9096`) while degrading in-domain test accuracy (`-0.0100`), human FP rate (`+0.0150`), and cross-domain ROC-AUC (`-0.0099` vs SP3 PyTorch / `-0.0102` vs ONNX INT8) and cross-domain accuracy (`-0.0120`).
