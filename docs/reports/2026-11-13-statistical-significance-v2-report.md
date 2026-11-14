# Statistical Significance & Bootstrap Evaluation Report (KazAI-Bench v2)

## 1. Executive Summary

- **Test Dataset:** `C:\Users\Roza\Desktop\projects\kazakh-ai-text-detection\.worktrees\cpu-onnx-distilled-upgrade\data\kazai_bench_v2_test.csv` (`N = 400`)
- **Inference Backends Compared:** `dual_stream_pt`, `semantic_only` (`gate=1.0`), `onnx_int8` (`onnx`)
- **Calibrated Decision Threshold:** `tau = 0.2500`
- **Bootstrap Resamples:** `B = 1000` (seed=`42`)
- **Mean Adaptive Context Gate (Dual-Stream PT):** `0.5508`
- **McNemar Overall (Dual-Stream PT vs Semantic-Only):** `chi2 = 0.2500`, `p = 0.617075`, `exact_p = 0.625000`, `significant_0_05 = False`
- **McNemar Quantization Parity (ONNX INT8 vs Dual-Stream PT):** `chi2 = 0.0000`, `p = 1.000000`, `exact_p = 1.000000`
- **McNemar ONNX INT8 vs Semantic-Only:** `chi2 = 0.2500`, `p = 0.617075`, `exact_p = 0.625000`, `significant_0_05 = False`

---

## 2. Full Test Set Metrics & 95% Bootstrap Confidence Intervals

| Model Variant | ROC-AUC (95% CI) | FPR@95%TPR | Accuracy (95% CI) | Macro-F1 (95% CI) | Binary F1 | FPR at tau |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dual-Stream PyTorch (FP32) | 0.9093 [0.8801, 0.9359] | 0.3250 | 0.8399 [0.8025, 0.8750] | 0.8395 [0.8024, 0.8749] | 0.8416 | 0.1700 |
| Semantic-Only (gate=1.0) | 0.9105 [0.8825, 0.9362] | 0.3750 | 0.8347 [0.7975, 0.8700] | 0.8343 [0.7959, 0.8696] | 0.8366 | 0.1750 |
| Dual-Stream ONNX (INT8) | 0.9092 [0.8799, 0.9357] | 0.3250 | 0.8399 [0.8025, 0.8750] | 0.8395 [0.8024, 0.8749] | 0.8416 | 0.1700 |

- **Bootstrap Delta (Dual-Stream PT - Semantic-Only) ROC-AUC 95% CI:** `-0.0012 [-0.0104, 0.0079]`
- **Bootstrap Delta (Dual-Stream PT - Semantic-Only) Accuracy 95% CI:** `0.0051 [-0.0050, 0.0150]`

---

## 3. Length-Stratified Subgroup Analysis

| Subgroup | Rule | N (Human / AI) | Dual-Stream AUC / F1 | Semantic-Only AUC / F1 | ONNX INT8 AUC / F1 | McNemar p (PT vs Sem / ONNX vs PT / Human FP) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Short Texts | `char_len <= 80` | 76 (54 / 22) | 0.9411 / 0.8344 | 0.9453 / 0.8344 | 0.9402 / 0.8344 | 1.0000 / 1.0000 / 1.0000 |
| At/Below Median Word Length | `word_count <= 22` | 202 (133 / 69) | 0.9314 / 0.8480 | 0.9244 / 0.8371 | 0.9314 / 0.8480 | 0.4795 / 1.0000 / 1.0000 |

---

## 4. McNemar Contingency Matrices

- **Dual-Stream PT vs Semantic-Only (Full Test Set, N=400):** `[[333, 3], [1, 63]]` (PT-only correct: `3`, Semantic-only correct: `1`)
- **ONNX INT8 vs Dual-Stream PT (Full Test Set, N=400):** `[[336, 0], [0, 64]]` (ONNX-only correct: `0`, PT-only correct: `0`)
- **ONNX INT8 vs Semantic-Only (Full Test Set, N=400):** `[[333, 3], [1, 63]]` (ONNX-only correct: `3`, Semantic-only correct: `1`)
