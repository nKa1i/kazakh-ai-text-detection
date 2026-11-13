# Phase 4: Cross-Domain Multi-Genre Robustness Benchmark Report

## 1. Executive Summary

- **Inference Backend:** `onnx`
- **Evaluated Documents:** 500 across 5 functional Kazakh genres (`news`, `academic`, `official_legal`, `fiction_literature`, `social_casual`)
- **Global Calibrated Threshold:** `tau = 0.2500`
- **Aggregate ROC-AUC:** `0.8803`
- **Aggregate FPR@95%TPR:** `0.5440`
- **Aggregate Macro-F1 (at tau = 0.2500):** `0.8060`
- **Closed-Set 5-Family Attribution Accuracy (where labeled):** `N/A` (known-family samples: `0`)
- **Unseen Generator OOD Flag Recall:** `67.60%` (unseen AI samples: `250`)

---

## 2. Per-Domain Robustness & Transfer Gap Table

| Domain Key | Genre Name | N | ROC-AUC | FPR@95%TPR | Macro-F1 | Accuracy | Transfer Gap vs News | Attribution Acc | Unseen OOD Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `news` | News / Journalism | 100 | 0.7844 | 0.9800 | 0.7190 | 0.7200 | +0.0000 | N/A | 66.0% |
| `academic` | Academic / Technical | 100 | 0.9980 | 0.0200 | 0.9700 | 0.9700 | -0.2136 | N/A | 64.0% |
| `official_legal` | Government / Legal | 100 | 0.7908 | 0.6600 | 0.6862 | 0.6900 | -0.0064 | N/A | 56.0% |
| `fiction_literature` | Literary / Fiction | 100 | 0.9112 | 0.5200 | 0.8300 | 0.8300 | -0.1268 | N/A | 66.0% |
| `social_casual` | Casual / Social Media | 100 | 0.8772 | 0.4400 | 0.8174 | 0.8200 | -0.0928 | N/A | 86.0% |
| **Aggregate** | **All 5 Genres** | **500** | **0.8803** | **0.5440** | **0.8060** | **0.8060** | **0.2136 (max)** | **N/A** | **67.6%** |

---

## 3. Threshold Calibration Stability Curve (`tau in [0.10, 0.90]`)

| Threshold (`tau`) | Aggregate FPR | Aggregate TPR | Aggregate Macro-F1 |
| :---: | :---: | :---: | :---: |
| `0.1000` | 0.2160 | 0.8120 | 0.7980 |
| `0.2000` | 0.1960 | 0.8000 | 0.8020 |
| `0.2500` | 0.1840 | 0.7960 | 0.8060 |
| `0.3500` | 0.1760 | 0.7960 | 0.8100 |
| `0.5000` | 0.1640 | 0.7840 | 0.8099 |
| `0.6500` | 0.1600 | 0.7640 | 0.8017 |
| `0.8000` | 0.1400 | 0.7280 | 0.7931 |
| `0.9000` | 0.1160 | 0.6960 | 0.7881 |

---

## 4. Per-Generator Detection & OOD Breakdown

| Generator | N | Is AI | In Known 5-Family Set | Mean AI Prob | Predicted AI Rate | OOD Flag Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Adaption-LLM-Kazakh` | 100 | True | False | 0.5921 | 0.6200 | 0.6100 |
| `Alpaca-Kazakh-LLM` | 100 | True | False | 0.8769 | 0.9000 | 0.6500 |
| `Qwen-2.5-7B-Instruct` | 50 | True | False | 0.8949 | 0.9400 | 0.8600 |
| `human` | 250 | False | False | 0.1680 | 0.1840 | 0.1640 |

---

## 5. LaTeX Table Artifact for Manuscript Inclusion

```latex
\begin{table}[htbp]
\centering
\caption{Cross-Domain Multi-Genre Robustness Benchmark Across Five Kazakh Functional Styles ($\tau = 0.2500$, backend=onnx).}
\label{tab:phase4_cross_domain_robustness}
\begin{tabular}{lcccccc}
\hline
\textbf{Genre / Domain} & \textbf{ROC-AUC} & \textbf{FPR@95\%TPR} & \textbf{Macro-F1} & \textbf{Acc.} & \textbf{$\Delta$ AUC vs. News} & \textbf{Unseen OOD Recall} \\
\hline
News / Journalism & 0.7844 & 0.9800 & 0.7190 & 0.7200 & +0.0000 & 66.0\% \\
Academic / Technical & 0.9980 & 0.0200 & 0.9700 & 0.9700 & -0.2136 & 64.0\% \\
Government / Legal & 0.7908 & 0.6600 & 0.6862 & 0.6900 & -0.0064 & 56.0\% \\
Literary / Fiction & 0.9112 & 0.5200 & 0.8300 & 0.8300 & -0.1268 & 66.0\% \\
Casual / Social Media & 0.8772 & 0.4400 & 0.8174 & 0.8200 & -0.0928 & 86.0\% \\
\hline
\textbf{Aggregate / Mean} & \textbf{0.8803} & \textbf{0.5440} & \textbf{0.8060} & \textbf{0.8060} & \textbf{0.2136} & \textbf{67.6\%} \\
\hline
\end{tabular}
\end{table}
```


---

## 6. Empirical KazAI-Bench v2 Attribution & 3-Fold LOGO Unseen Detection

- **Profiler Mode:** `kazai_v2_empirical` (`tau_ood = 1.08`)
- **Closed-Set 3-Generator Attribution Accuracy (All AI, N=250):** `60.4%` (Balanced Recall: `55.3%`)
- **Closed-Set Accuracy (Stage-1 Flagged AI, N=199):** `65.3%`
- **Mean 3-Fold LOGO Unseen OOD Recall:** `21.0%` (Stage-1 Gated: `17.7%`)

### 6.1 Closed-Set Generator Attribution (Cross-Domain Test)

| Generator Family | N (AI) | Raw Attribution Recall | Stage-1 Flagged (N) | Stage-1 Flagged Attribution Recall |
| :--- | :---: | :---: | :---: | :---: |
| `Alpaca-Kazakh-LLM` | 100 | 72.0% | 90 | 72.2% |
| `Qwen-2.5-7B-Instruct` | 50 | 30.0% | 47 | 27.7% |
| `Adaption-LLM-Kazakh` | 100 | 64.0% | 62 | 83.9% |

### 6.2 3-Fold Leave-One-Generator-Out (LOGO) Unseen OOD Detection

| Held-Out Unseen Generator | N | Raw Unseen OOD Recall | Stage-1 Gated OOD Recall | Seen-Family ID Retention |
| :--- | :---: | :---: | :---: | :---: |
| `Alpaca-Kazakh-LLM` | 100 | 35.0% | 30.0% | 84.0% |
| `Qwen-2.5-7B-Instruct` | 50 | 10.0% | 10.0% | 88.0% |
| `Adaption-LLM-Kazakh` | 100 | 18.0% | 13.0% | 84.7% |