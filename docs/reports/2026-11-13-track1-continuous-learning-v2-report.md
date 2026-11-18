# Track 1: Continuous Learning & Dynamic FST Lexicon Adaptation Report

## 1. Executive Summary

- **Evaluation Timestamp:** `2026-11-18T09:20:52.134890+00:00`
- **Inference Backend:** `onnx` (`calibrated_threshold = 0.3650`)
- **Verified Social Batches Evaluated:** `7` (`342` verified human comments)
- **Promoted Novel Stems Active in Overlay:** `12` (`адрес, барбершоп, заказ, кассир, клиент, лаваш, лимонад, мастер, пост, салат, салон, стил`)
- **Pending Persistent Buffer Candidates:** `324`
- **Social OOV Stem Occurrences (Before -> After):** `2067 -> 2017` (`-50` stems, `2.42%` reduction)
- **Dynamic Morphology Gate Shift (Delta g):** `0.5600 -> 0.5584` (`-0.0016`, increasing morphological stream weight $1 - g$ from `0.4400` to `0.4416`)
- **Phase 4 Cross-Domain Shadow Benchmark Guard (`500` Docs):** `ROC-AUC = 0.8973`, `FPR@95%TPR = 0.4760`, `Zero Regression Verified = True`

---

## 2. Before-vs-After Adaptation on Verified Human Social Media Comments

| Metric | Before (Static FST Baseline) | After (Continuous FST Overlay) | Delta / Shift |
| :--- | :---: | :---: | :---: |
| Verified Human Comments ($N$) | 342 | 342 | 0 |
| OOV Stem Occurrences | 2067 | 2017 | -50 (-2.42%) |
| Newly Recognized Stem Occurrences | 0 | 67 | +67 |
| Newly Segmented Surface Tokens | 0 | 27 | +27 |
| Human False-Positive Rate ($\tau = 0.3650$) | 0.2193 | 0.2222 | +0.0029 |
| Mean Context Gate Weight ($g$) | 0.5600 | 0.5584 | -0.0016 |
| Mean Morphological Stream Weight ($1 - g$) | 0.4400 | 0.4416 | +0.0016 |

---

## 3. Phase 4 5-Genre Cross-Domain Shadow Benchmark Verification

| Domain Key | Genre Name | N | ROC-AUC (After) | FPR@95%TPR (After) | Macro-F1 (After) | Accuracy (After) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `news` | News / Journalism | 100 | 0.7916 | 0.5800 | 0.6892 | 0.6900 |
| `academic` | Academic / Technical | 100 | 0.9964 | 0.0200 | 0.9700 | 0.9700 |
| `official_legal` | Government / Legal | 100 | 0.8320 | 0.7000 | 0.7360 | 0.7500 |
| `fiction_literature` | Literary / Fiction | 100 | 0.9532 | 0.2200 | 0.9000 | 0.9000 |
| `social_casual` | Casual / Social Media | 100 | 0.9068 | 0.4600 | 0.7756 | 0.7800 |
| **Aggregate** | **All 5 Genres** | **500** | **0.8973** | **0.4760** | **0.8178** | **0.8180** |

---

## 4. Promoted Discovered Lexicon Inventory

| Canonical Root | Vowel Harmony | Coda Class | Promotion Rule | Distinct Posts | Observed Affixes |
| :--- | :---: | :---: | :--- | :---: | :--- |
| `адрес` | soft | voiceless | `voiceless_coda_assimilation` | 2 | `-ті, -і` |
| `барбершоп` | hard | voiceless | `voiceless_coda_assimilation` | 2 | `-та, -қа` |
| `заказ` | hard | voiced | `multi_post_paradigm` | 2 | `-да, -ды` |
| `кассир` | soft | voiced | `multi_post_paradigm` | 2 | `-дің, -лер` |
| `клиент` | soft | voiceless | `voiceless_coda_assimilation` | 2 | `-пен, -тер` |
| `лаваш` | hard | voiceless | `voiceless_coda_assimilation` | 2 | `-тар` |
| `лимонад` | hard | voiced | `voiceless_coda_assimilation` | 2 | `-тар` |
| `мастер` | soft | voiced | `cross_post_recurrence` | 3 | `-дің, -лер` |
| `пост` | hard | voiceless | `voiceless_coda_assimilation` | 2 | `-та, -тың` |
| `салат` | hard | voiceless | `voiceless_coda_assimilation` | 2 | `-тар, -тың` |
| `салон` | hard | voiced | `multi_post_paradigm` | 2 | `-ның, -ы` |
| `стил` | soft | voiced | `multi_post_paradigm` | 2 | `-і, -ім` |

---

## 5. LaTeX Table for Thesis & Manuscript Inclusion

```latex
\begin{table}[htbp]
\centering
\caption{Before-vs-After Continuous FST Lexicon Adaptation on Verified Kazakh Social Comments and 500-Document Shadow Benchmark ($\tau = 0.3650$, backend=onnx).}
\label{tab:continuous_learning_before_after}
\begin{tabular}{lccc}
\hline
\textbf{Evaluation Dimension / Metric} & \textbf{Before (Static FST)} & \textbf{After (Auto-FST Loop)} & \textbf{$\Delta$ Shift} \\
\hline
Social OOV Stem Occurrences ($N=342$) & 2067 & 2017 & -50 (-2.4\%) \\
Newly Recognized Stem Occurrences & 0 & 67 & +67 \\
Newly Segmented Surface Tokens & 0 & 27 & +27 \\
Mean Context Gate Weight ($g$) & 0.5600 & 0.5584 & -0.0016 \\
Mean Morphological Stream Weight ($1 - g$) & 0.4400 & 0.4416 & +0.0016 \\
Social Human FPR ($\tau = 0.3650$) & 0.2193 & 0.2222 & +0.0029 \\
5-Genre Benchmark ROC-AUC ($N=500$) & 0.8974 & 0.8973 & -0.0001 \\
5-Genre Benchmark FPR@95\%TPR & 0.4760 & 0.4760 & +0.0000 \\
\hline
\end{tabular}
\end{table}
```
