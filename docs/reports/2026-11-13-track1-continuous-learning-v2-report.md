# Track 1: Continuous Learning & Dynamic FST Lexicon Adaptation Report

## 1. Executive Summary

- **Evaluation Timestamp:** `2026-11-14T06:29:32.095175+00:00`
- **Inference Backend:** `onnx` (`calibrated_threshold = 0.2500`)
- **Verified Social Batches Evaluated:** `7` (`342` verified human comments)
- **Promoted Novel Stems Active in Overlay:** `45` (`ала, алма, алған, апат, атақ, болғ, біреу, дәм, дәрігер, есім, жасау, жолдар, жыл, жібер, жүр, кассир, клиент, клиенттер, күту, күш, лаваш, лайық, мастер, маңыз, орналас, орын, ресторан, салат, салон, сияқ, тамақ, тапсырыс, таң, түр, шаш, шашым, шеберлік, істе, қажет, қорқыныш, қыздар, қыс, үйрену, ұйық, ұқып`)
- **Pending Persistent Buffer Candidates:** `510`
- **Social OOV Stem Occurrences (Before -> After):** `2785 -> 2489` (`-296` stems, `10.63%` reduction)
- **Dynamic Morphology Gate Shift (Delta g):** `0.5526 -> 0.5526` (`+0.0000`, increasing morphological stream weight $1 - g$ from `0.4474` to `0.4474`)
- **Phase 4 Cross-Domain Shadow Benchmark Guard (`500` Docs):** `ROC-AUC = 0.8803`, `FPR@95%TPR = 0.5440`, `Zero Regression Verified = True`

---

## 2. Before-vs-After Adaptation on Verified Human Social Media Comments

| Metric | Before (Static FST Baseline) | After (Continuous FST Overlay) | Delta / Shift |
| :--- | :---: | :---: | :---: |
| Verified Human Comments ($N$) | 342 | 342 | 0 |
| OOV Stem Occurrences | 2785 | 2489 | -296 (-10.63%) |
| Newly Recognized Stem Occurrences | 0 | 325 | +325 |
| Newly Segmented Surface Tokens | 0 | 143 | +143 |
| Human False-Positive Rate ($\tau = 0.2500$) | 0.2047 | 0.2018 | -0.0029 |
| Mean Context Gate Weight ($g$) | 0.5526 | 0.5526 | +0.0000 |
| Mean Morphological Stream Weight ($1 - g$) | 0.4474 | 0.4474 | +0.0000 |

---

## 3. Phase 4 5-Genre Cross-Domain Shadow Benchmark Verification

| Domain Key | Genre Name | N | ROC-AUC (After) | FPR@95%TPR (After) | Macro-F1 (After) | Accuracy (After) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `news` | News / Journalism | 100 | 0.7728 | 0.9800 | 0.7190 | 0.7200 |
| `academic` | Academic / Technical | 100 | 0.9980 | 0.0200 | 0.9700 | 0.9700 |
| `official_legal` | Government / Legal | 100 | 0.7944 | 0.5400 | 0.6862 | 0.6900 |
| `fiction_literature` | Literary / Fiction | 100 | 0.9120 | 0.5000 | 0.8199 | 0.8200 |
| `social_casual` | Casual / Social Media | 100 | 0.8764 | 0.4200 | 0.8279 | 0.8300 |
| **Aggregate** | **All 5 Genres** | **500** | **0.8803** | **0.5440** | **0.8060** | **0.8060** |

---

## 4. Promoted Discovered Lexicon Inventory

| Canonical Root | Vowel Harmony | Coda Class | Promotion Rule | Distinct Posts | Observed Affixes |
| :--- | :---: | :---: | :--- | :---: | :--- |
| `ала` | hard | voiced | `cross_post_recurrence` | 3 | `-ды, -сың` |
| `алма` | hard | voiced | `multi_post_paradigm` | 2 | `-йды, -ты` |
| `алған` | hard | voiced | `multi_post_paradigm` | 2 | `-ды, -ы` |
| `апат` | hard | voiceless | `voiceless_coda_assimilation` | 2 | `-тар, -қа` |
| `атақ` | hard | voiceless | `voiceless_coda_assimilation` | 2 | `-ты` |
| `болғ` | hard | voiced | `multi_post_paradigm` | 2 | `-ым, -ың` |
| `біреу` | soft | voiced | `multi_post_paradigm` | 2 | `-ге, -дің` |
| `дәм` | soft | voiced | `cross_post_recurrence` | 9 | `-ді, -і` |
| `дәрігер` | soft | voiced | `multi_post_paradigm` | 2 | `-дің, -лер` |
| `есім` | soft | voiced | `multi_post_paradigm` | 2 | `-ді, -нің` |
| `жасау` | hard | voiced | `cross_post_recurrence` | 3 | `-ы, -ға` |
| `жолдар` | hard | voiced | `multi_post_paradigm` | 2 | `-дың, -ы` |
| `жыл` | hard | voiced | `cross_post_recurrence` | 6 | `-ы, -ға` |
| `жібер` | soft | voiced | `multi_post_paradigm` | 2 | `-ген, -ді` |
| `жүр` | soft | voiced | `cross_post_recurrence` | 3 | `-ген, -ді, -еді` |
| `кассир` | soft | voiced | `multi_post_paradigm` | 2 | `-дің, -лер` |
| `клиент` | soft | voiceless | `voiceless_coda_assimilation` | 2 | `-ке, -пен` |
| `клиенттер` | soft | voiced | `multi_post_paradigm` | 2 | `-мен, -ің` |
| `күту` | soft | voiced | `multi_post_paradigm` | 2 | `-ге, -мен` |
| `күш` | soft | voiceless | `cross_post_recurrence` | 10 | `-ті, -і` |
| `лаваш` | hard | voiceless | `voiceless_coda_assimilation` | 2 | `-тар` |
| `лайық` | hard | voiceless | `voiceless_coda_assimilation` | 2 | `-ты` |
| `мастер` | soft | voiced | `multi_post_paradigm` | 2 | `-ге, -дің` |
| `маңыз` | hard | voiced | `multi_post_paradigm` | 2 | `-ды, -ы` |
| `орналас` | hard | voiceless | `voiceless_coda_assimilation` | 2 | `-қан` |
| `орын` | hard | voiced | `cross_post_recurrence` | 4 | `-ы, -ым` |
| `ресторан` | hard | voiced | `multi_post_paradigm` | 2 | `-ның, -ы` |
| `салат` | hard | voiceless | `voiceless_coda_assimilation` | 2 | `-тар, -тың` |
| `салон` | hard | voiced | `multi_post_paradigm` | 2 | `-ның, -ы` |
| `сияқ` | hard | voiceless | `voiceless_coda_assimilation` | 2 | `-ты` |
| `тамақ` | hard | voiceless | `voiceless_coda_assimilation` | 2 | `-тар` |
| `тапсырыс` | hard | voiceless | `voiceless_coda_assimilation` | 2 | `-ты` |
| `таң` | hard | voiced | `cross_post_recurrence` | 3 | `-да, -ның` |
| `түр` | soft | voiced | `cross_post_recurrence` | 3 | `-лер, -і` |
| `шаш` | hard | voiceless | `cross_post_recurrence` | 3 | `-ты, -ы` |
| `шашым` | hard | voiced | `cross_post_recurrence` | 3 | `-ды, -ның` |
| `шеберлік` | soft | voiceless | `voiceless_coda_assimilation` | 2 | `-ке, -і` |
| `істе` | soft | voiced | `multi_post_paradigm` | 2 | `-ген, -йді` |
| `қажет` | soft | voiceless | `voiceless_coda_assimilation` | 2 | `-ті` |
| `қорқыныш` | hard | voiceless | `voiceless_coda_assimilation` | 2 | `-ты` |
| `қыздар` | hard | voiced | `cross_post_recurrence` | 3 | `-ы, -ға` |
| `қыс` | hard | voiceless | `cross_post_recurrence` | 3 | `-ы, -қа` |
| `үйрену` | soft | voiced | `multi_post_paradigm` | 2 | `-ден, -і` |
| `ұйық` | hard | voiceless | `voiceless_coda_assimilation` | 2 | `-та` |
| `ұқып` | hard | voiceless | `voiceless_coda_assimilation` | 2 | `-ты` |

---

## 5. LaTeX Table for Thesis & Manuscript Inclusion

```latex
\begin{table}[htbp]
\centering
\caption{Before-vs-After Continuous FST Lexicon Adaptation on Verified Kazakh Social Comments and 500-Document Shadow Benchmark ($\tau = 0.2500$, backend=onnx).}
\label{tab:continuous_learning_before_after}
\begin{tabular}{lccc}
\hline
\textbf{Evaluation Dimension / Metric} & \textbf{Before (Static FST)} & \textbf{After (Auto-FST Loop)} & \textbf{$\Delta$ Shift} \\
\hline
Social OOV Stem Occurrences ($N=342$) & 2785 & 2489 & -296 (-10.6\%) \\
Newly Recognized Stem Occurrences & 0 & 325 & +325 \\
Newly Segmented Surface Tokens & 0 & 143 & +143 \\
Mean Context Gate Weight ($g$) & 0.5526 & 0.5526 & +0.0000 \\
Mean Morphological Stream Weight ($1 - g$) & 0.4474 & 0.4474 & +0.0000 \\
Social Human FPR ($\tau = 0.2500$) & 0.2047 & 0.2018 & -0.0029 \\
5-Genre Benchmark ROC-AUC ($N=500$) & 0.8800 & 0.8803 & +0.0003 \\
5-Genre Benchmark FPR@95\%TPR & 0.5440 & 0.5440 & +0.0000 \\
\hline
\end{tabular}
\end{table}
```
