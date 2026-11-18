# Phase 4: Cross-Domain Multi-Genre Robustness Benchmark Report

## 1. Executive Summary

- **Inference Backend:** `onnx`
- **Evaluated Documents:** 500 across 5 functional Kazakh genres (`news`, `academic`, `official_legal`, `fiction_literature`, `social_casual`)
- **Global Calibrated Threshold:** `tau = 0.3650`
- **Aggregate ROC-AUC:** `0.8970`
- **Aggregate FPR@95%TPR:** `0.4760`
- **Aggregate Macro-F1 (at tau = 0.3650):** `0.8177`
- **Closed-Set 5-Family Attribution Accuracy (where labeled):** `N/A` (known-family samples: `0`)
- **Unseen Generator OOD Flag Recall:** `66.80%` (unseen AI samples: `250`)

---

## 2. Per-Domain Robustness & Transfer Gap Table

| Domain Key | Genre Name | N | ROC-AUC | FPR@95%TPR | Macro-F1 | Accuracy | Transfer Gap vs News | Attribution Acc | Unseen OOD Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `news` | News / Journalism | 100 | 0.7920 | 0.5800 | 0.6892 | 0.6900 | +0.0000 | N/A | 60.0% |
| `academic` | Academic / Technical | 100 | 0.9964 | 0.0200 | 0.9700 | 0.9700 | -0.2044 | N/A | 66.0% |
| `official_legal` | Government / Legal | 100 | 0.8312 | 0.7000 | 0.7120 | 0.7300 | -0.0392 | N/A | 48.0% |
| `fiction_literature` | Literary / Fiction | 100 | 0.9548 | 0.2200 | 0.9000 | 0.9000 | -0.1628 | N/A | 72.0% |
| `social_casual` | Casual / Social Media | 100 | 0.9040 | 0.4400 | 0.7971 | 0.8000 | -0.1120 | N/A | 88.0% |
| **Aggregate** | **All 5 Genres** | **500** | **0.8970** | **0.4760** | **0.8177** | **0.8180** | **0.2044 (max)** | **N/A** | **66.8%** |

---

## 3. Threshold Calibration Stability Curve (`tau in [0.10, 0.90]`)

| Threshold (`tau`) | Aggregate FPR | Aggregate TPR | Aggregate Macro-F1 |
| :---: | :---: | :---: | :---: |
| `0.1000` | 0.2840 | 0.8760 | 0.7947 |
| `0.2000` | 0.2320 | 0.8400 | 0.8037 |
| `0.2500` | 0.2000 | 0.8200 | 0.8100 |
| `0.3500` | 0.1520 | 0.7840 | 0.8158 |
| `0.5000` | 0.1160 | 0.7480 | 0.8151 |
| `0.6500` | 0.0840 | 0.6880 | 0.7994 |
| `0.8000` | 0.0640 | 0.6320 | 0.7789 |
| `0.9000` | 0.0400 | 0.5560 | 0.7477 |

---

## 4. Per-Generator Detection & OOD Breakdown

| Generator | N | Is AI | In Known 5-Family Set | Mean AI Prob | Predicted AI Rate | OOD Flag Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Adaption-LLM-Kazakh` | 100 | True | False | 0.4868 | 0.5600 | 0.5400 |
| `Alpaca-Kazakh-LLM` | 100 | True | False | 0.8885 | 0.9300 | 0.6900 |
| `Qwen-2.5-7B-Instruct` | 50 | True | False | 0.8735 | 0.9200 | 0.8800 |
| `human` | 250 | False | False | 0.1430 | 0.1440 | 0.1400 |

---

## 5. LaTeX Table Artifact for Manuscript Inclusion

```latex
\begin{table}[htbp]
\centering
\caption{Cross-Domain Multi-Genre Robustness Benchmark Across Five Kazakh Functional Styles ($\tau = 0.3650$, backend=onnx).}
\label{tab:phase4_cross_domain_robustness}
\begin{tabular}{lcccccc}
\hline
\textbf{Genre / Domain} & \textbf{ROC-AUC} & \textbf{FPR@95\%TPR} & \textbf{Macro-F1} & \textbf{Acc.} & \textbf{$\Delta$ AUC vs. News} & \textbf{Unseen OOD Recall} \\
\hline
News / Journalism & 0.7920 & 0.5800 & 0.6892 & 0.6900 & +0.0000 & 60.0\% \\
Academic / Technical & 0.9964 & 0.0200 & 0.9700 & 0.9700 & -0.2044 & 66.0\% \\
Government / Legal & 0.8312 & 0.7000 & 0.7120 & 0.7300 & -0.0392 & 48.0\% \\
Literary / Fiction & 0.9548 & 0.2200 & 0.9000 & 0.9000 & -0.1628 & 72.0\% \\
Casual / Social Media & 0.9040 & 0.4400 & 0.7971 & 0.8000 & -0.1120 & 88.0\% \\
\hline
\textbf{Aggregate / Mean} & \textbf{0.8970} & \textbf{0.4760} & \textbf{0.8177} & \textbf{0.8180} & \textbf{0.2044} & \textbf{66.8\%} \\
\hline
\end{tabular}
\end{table}
```


---

## 6. Empirical KazAI-Bench v2 Attribution & 3-Fold LOGO Unseen Detection

- **Profiler Mode:** `kazai_v2_empirical` (`tau_ood = 1.08`)
- **Closed-Set 3-Generator Attribution Accuracy (All AI, N=250):** `60.4%` (Balanced Recall: `55.3%`)
- **Closed-Set Accuracy (Stage-1 Flagged AI, N=195):** `62.6%`
- **Mean 3-Fold LOGO Unseen OOD Recall:** `21.0%` (Stage-1 Gated: `17.3%`)

### 6.1 Closed-Set Generator Attribution (Cross-Domain Test)

| Generator Family | N (AI) | Raw Attribution Recall | Stage-1 Flagged (N) | Stage-1 Flagged Attribution Recall |
| :--- | :---: | :---: | :---: | :---: |
| `Alpaca-Kazakh-LLM` | 100 | 72.0% | 93 | 71.0% |
| `Qwen-2.5-7B-Instruct` | 50 | 30.0% | 46 | 32.6% |
| `Adaption-LLM-Kazakh` | 100 | 64.0% | 56 | 73.2% |

### 6.2 3-Fold Leave-One-Generator-Out (LOGO) Unseen OOD Detection

| Held-Out Unseen Generator | N | Raw Unseen OOD Recall | Stage-1 Gated OOD Recall | Seen-Family ID Retention |
| :--- | :---: | :---: | :---: | :---: |
| `Alpaca-Kazakh-LLM` | 100 | 35.0% | 32.0% | 84.0% |
| `Qwen-2.5-7B-Instruct` | 50 | 10.0% | 8.0% | 88.0% |
| `Adaption-LLM-Kazakh` | 100 | 18.0% | 12.0% | 84.7% |