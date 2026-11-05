# Track 1: Continuous Learning & Dynamic FST Lexicon Adaptation Report

## 1. Executive Summary

- **Evaluation Timestamp:** `2026-11-05T14:32:04.551183+00:00`
- **Verified Social Batches Evaluated:** `2` (`29` verified human comments)
- **Promoted Novel Stems Active in Overlay:** `10` (`билет, жиіркеніш, мазақ, ниет, официант, сөйле, сөйлеу, қайнат, қалдыр, қонақ`)
- **Pending Persistent Buffer Candidates:** `80`
- **Social OOV Stem Occurrences (Before -> After):** `360 -> 332` (`-28` stems, `7.78%` reduction)
- **Dynamic Morphology Gate Shift (Delta g):** `0.6180 -> 0.5991` (`-0.0189`, increasing morphological stream weight $1 - g$ from `0.3820` to `0.4009`)
- **Phase 4 500-Doc Shadow Benchmark Guard:** `ROC-AUC = 1.0000`, `FPR@95%TPR = 0.0000`, `Zero Regression Verified = True`

---

## 2. Before-vs-After Adaptation on Verified Human Social Media Comments

| Metric | Before (Static FST Baseline) | After (Continuous FST Overlay) | Delta / Shift |
| :--- | :---: | :---: | :---: |
| Verified Human Comments ($N$) | 29 | 29 | 0 |
| OOV Stem Occurrences | 360 | 332 | -28 (-7.78%) |
| Newly Recognized Stem Occurrences | 0 | 28 | +28 |
| Newly Segmented Surface Tokens | 0 | 16 | +16 |
| Human False-Positive Rate ($\tau = 0.9980$) | 0.0000 | 0.0000 | +0.0000 |
| Mean Context Gate Weight ($g$) | 0.6180 | 0.5991 | -0.0189 |
| Mean Morphological Stream Weight ($1 - g$) | 0.3820 | 0.4009 | +0.0189 |

---

## 3. Phase 4 5-Genre Cross-Domain Shadow Benchmark Verification

| Domain Key | Genre Name | N | ROC-AUC (After) | FPR@95%TPR (After) | Macro-F1 (After) | Accuracy (After) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `news` | News / Journalism | 100 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| `academic` | Academic / Technical | 100 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| `official_legal` | Government / Legal | 100 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| `fiction_literature` | Literary / Fiction | 100 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| `social_casual` | Casual / Social Media | 100 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| **Aggregate** | **All 5 Genres** | **500** | **1.0000** | **0.0000** | **1.0000** | **1.0000** |

---

## 4. Promoted Discovered Lexicon Inventory

| Canonical Root | Vowel Harmony | Coda Class | Promotion Rule | Distinct Posts | Observed Affixes |
| :--- | :---: | :---: | :--- | :---: | :--- |
| `билет` | soft | voiceless | `voiceless_coda_assimilation` | 1 | `-тер` |
| `жиіркеніш` | soft | voiceless | `voiceless_coda_assimilation` | 1 | `-ті` |
| `мазақ` | hard | voiceless | `voiceless_coda_assimilation` | 1 | `-та` |
| `ниет` | soft | voiceless | `voiceless_coda_assimilation` | 1 | `-пен` |
| `официант` | hard | voiceless | `voiceless_coda_assimilation` | 1 | `-тан` |
| `сөйле` | soft | voiced | `multi_post_paradigm` | 2 | `-ген, -йді` |
| `сөйлеу` | soft | voiced | `multi_post_paradigm` | 2 | `-ге, -ді` |
| `қайнат` | hard | voiceless | `voiceless_coda_assimilation` | 1 | `-ты` |
| `қалдыр` | hard | voiced | `multi_post_paradigm` | 2 | `-ды, -ған` |
| `қонақ` | hard | voiceless | `voiceless_coda_assimilation` | 1 | `-қа` |

---

## 5. LaTeX Table for Thesis & Manuscript Inclusion

```latex
\begin{table}[htbp]
\centering
\caption{Before-vs-After Continuous FST Lexicon Adaptation on Live Kazakh Threads Comments and 500-Document Shadow Benchmark ($\tau = 0.9980$).}
\label{tab:continuous_learning_before_after}
\begin{tabular}{lccc}
\hline
\textbf{Evaluation Dimension / Metric} & \textbf{Before (Static FST)} & \textbf{After (Auto-FST Loop)} & \textbf{$\Delta$ Shift} \\
\hline
Social OOV Stem Occurrences ($N=29$) & 360 & 332 & -28 (-7.8\%) \\
Newly Recognized Stem Occurrences & 0 & 28 & +28 \\
Newly Segmented Surface Tokens & 0 & 16 & +16 \\
Mean Context Gate Weight ($g$) & 0.6180 & 0.5991 & -0.0189 \\
Mean Morphological Stream Weight ($1 - g$) & 0.3820 & 0.4009 & +0.0189 \\
Social Human FPR ($\tau = 0.9980$) & 0.0000 & 0.0000 & +0.0000 \\
5-Genre Benchmark ROC-AUC ($N=500$) & 1.0000 & 1.0000 & +0.0000 \\
5-Genre Benchmark FPR@95\%TPR & 0.0000 & 0.0000 & +0.0000 \\
\hline
\end{tabular}
\end{table}
```
