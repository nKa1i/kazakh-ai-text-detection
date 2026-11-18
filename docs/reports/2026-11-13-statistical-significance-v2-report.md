# Statistical Significance & Bootstrap Evaluation Report (KazAI-Bench v2)

## 1. Executive Summary

- **Test Dataset:** `C:\Users\Roza\Desktop\projects\kazakh-ai-text-detection\data\kazai_bench_v2_test.csv` (`N = 400`)
- **Inference Backends Compared:** `dual_stream_pt`, `semantic_only` (`gate=1.0`), `onnx_int8` (`onnx`)
- **Calibrated Decision Threshold:** `tau = 0.3650`
- **Bootstrap Resamples:** `B = 1000` (seed=`42`)
- **Mean Adaptive Context Gate (Dual-Stream PT):** `0.5367`
- **McNemar Overall (Dual-Stream PT vs Semantic-Only):** `chi2 = 14.3289`, `p = 0.000153`, `exact_p = 0.000121`, `significant_0_05 = True`
- **McNemar Quantization Parity (ONNX INT8 vs Dual-Stream PT):** `chi2 = 0.0000`, `p = 1.000000`, `exact_p = 1.000000`
- **McNemar ONNX INT8 vs Semantic-Only:** `chi2 = 14.3289`, `p = 0.000153`, `exact_p = 0.000121`, `significant_0_05 = True`

---

## 2. Full Test Set Metrics & 95% Bootstrap Confidence Intervals

| Model Variant | ROC-AUC (95% CI) | FPR@95%TPR | Accuracy (95% CI) | Macro-F1 (95% CI) | Binary F1 | FPR at tau |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dual-Stream PyTorch (FP32) | 0.9252 [0.8997, 0.9482] | 0.3550 | 0.8524 [0.8174, 0.8850] | 0.8521 [0.8164, 0.8849] | 0.8529 | 0.1500 |
| Semantic-Only (gate=1.0) | 0.8706 [0.8357, 0.9022] | 0.4800 | 0.7667 [0.7250, 0.8075] | 0.7662 [0.7244, 0.8074] | 0.7692 | 0.2400 |
| Dual-Stream ONNX (INT8) | 0.9252 [0.8999, 0.9483] | 0.3600 | 0.8524 [0.8174, 0.8850] | 0.8521 [0.8164, 0.8849] | 0.8529 | 0.1500 |

- **Bootstrap Delta (Dual-Stream PT - Semantic-Only) ROC-AUC 95% CI:** `0.0546 [0.0293, 0.0849]`
- **Bootstrap Delta (Dual-Stream PT - Semantic-Only) Accuracy 95% CI:** `0.0858 [0.0425, 0.1300]`

---

## 3. Length-Stratified Subgroup Analysis

| Subgroup | Rule | N (Human / AI) | Dual-Stream AUC / F1 | Semantic-Only AUC / F1 | ONNX INT8 AUC / F1 | McNemar p (PT vs Sem / ONNX vs PT / Human FP) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Short Texts | `char_len <= 80` | 76 (54 / 22) | 0.9360 / 0.7989 | 0.9167 / 0.7614 | 0.9369 / 0.7989 | 0.5791 / 1.0000 / 0.5465 |
| At/Below Median Word Length | `word_count <= 22` | 202 (133 / 69) | 0.9278 / 0.8475 | 0.8765 / 0.7490 | 0.9285 / 0.8475 | 0.0021 / 1.0000 / 0.0062 |

---

## 4. McNemar Contingency Matrices

- **Dual-Stream PT vs Semantic-Only (Full Test Set, N=400):** `[[286, 55], [21, 38]]` (PT-only correct: `55`, Semantic-only correct: `21`)
- **ONNX INT8 vs Dual-Stream PT (Full Test Set, N=400):** `[[341, 0], [0, 59]]` (ONNX-only correct: `0`, PT-only correct: `0`)
- **ONNX INT8 vs Semantic-Only (Full Test Set, N=400):** `[[286, 55], [21, 38]]` (ONNX-only correct: `55`, Semantic-only correct: `21`)
