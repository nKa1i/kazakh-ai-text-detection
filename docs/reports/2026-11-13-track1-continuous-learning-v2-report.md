# Track 1: Continuous Learning & Dynamic FST Lexicon Adaptation Report

## 1. Executive Summary

- **Evaluation Timestamp:** `2026-11-14T14:24:46.418467+00:00`
- **Inference Backend:** `onnx` (`calibrated_threshold = 0.2500`)
- **Verified Social Batches Evaluated:** `7` (`342` verified human comments)
- **Promoted Novel Stems Active in Overlay:** `12` (`адрес, барбершоп, заказ, кассир, клиент, лаваш, лимонад, мастер, пост, салат, салон, стил`)
- **Pending Persistent Buffer Candidates:** `388`
- **Social OOV Stem Occurrences (Before -> After):** `2098 -> 2048` (`-50` stems, `2.38%` reduction)
- **Dynamic Morphology Gate Shift (Delta g):** `0.5526 -> 0.5525` (`-0.0001`, increasing morphological stream weight $1 - g$ from `0.4474` to `0.4475`)
- **Phase 4 Cross-Domain Shadow Benchmark Guard (`500` Docs):** `ROC-AUC = 0.8800`, `FPR@95%TPR = 0.5440`, `Zero Regression Verified = True`

---

## 2. Before-vs-After Adaptation on Verified Human Social Media Comments

| Metric | Before (Static FST Baseline) | After (Continuous FST Overlay) | Delta / Shift |
| :--- | :---: | :---: | :---: |
| Verified Human Comments ($N$) | 342 | 342 | 0 |
| OOV Stem Occurrences | 2098 | 2048 | -50 (-2.38%) |
| Newly Recognized Stem Occurrences | 0 | 67 | +67 |
| Newly Segmented Surface Tokens | 0 | 27 | +27 |
| Human False-Positive Rate ($\tau = 0.2500$) | 0.2047 | 0.2018 | -0.0029 |
| Mean Context Gate Weight ($g$) | 0.5526 | 0.5525 | -0.0001 |
| Mean Morphological Stream Weight ($1 - g$) | 0.4474 | 0.4475 | +0.0001 |

---

## 3. Phase 4 5-Genre Cross-Domain Shadow Benchmark Verification

| Domain Key | Genre Name | N | ROC-AUC (After) | FPR@95%TPR (After) | Macro-F1 (After) | Accuracy (After) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `news` | News / Journalism | 100 | 0.7824 | 0.9800 | 0.7190 | 0.7200 |
| `academic` | Academic / Technical | 100 | 0.9980 | 0.0200 | 0.9700 | 0.9700 |
| `official_legal` | Government / Legal | 100 | 0.7900 | 0.6600 | 0.6862 | 0.6900 |
| `fiction_literature` | Literary / Fiction | 100 | 0.9112 | 0.5200 | 0.8300 | 0.8300 |
| `social_casual` | Casual / Social Media | 100 | 0.8740 | 0.4600 | 0.8174 | 0.8200 |
| **Aggregate** | **All 5 Genres** | **500** | **0.8800** | **0.5440** | **0.8060** | **0.8060** |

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
\caption{Before-vs-After Continuous FST Lexicon Adaptation on Verified Kazakh Social Comments and 500-Document Shadow Benchmark ($\tau = 0.2500$, backend=onnx).}
\label{tab:continuous_learning_before_after}
\begin{tabular}{lccc}
\hline
\textbf{Evaluation Dimension / Metric} & \textbf{Before (Static FST)} & \textbf{After (Auto-FST Loop)} & \textbf{$\Delta$ Shift} \\
\hline
Social OOV Stem Occurrences ($N=342$) & 2098 & 2048 & -50 (-2.4\%) \\
Newly Recognized Stem Occurrences & 0 & 67 & +67 \\
Newly Segmented Surface Tokens & 0 & 27 & +27 \\
Mean Context Gate Weight ($g$) & 0.5526 & 0.5525 & -0.0001 \\
Mean Morphological Stream Weight ($1 - g$) & 0.4474 & 0.4475 & +0.0001 \\
Social Human FPR ($\tau = 0.2500$) & 0.2047 & 0.2018 & -0.0029 \\
5-Genre Benchmark ROC-AUC ($N=500$) & 0.8800 & 0.8800 & +0.0000 \\
5-Genre Benchmark FPR@95\%TPR & 0.5440 & 0.5440 & +0.0000 \\
\hline
\end{tabular}
\end{table}
```

---

## 6. Post-Hardening Addendum (2026-11-14 — Improvement 4)

Following the pre-hardening replay (`2026-11-14T06:29:32.095175+00:00`), `RegressionGuard` (`RESERVED_NATIVE_ROOTS = 598`, `_CLIPPED_NATIVE_STEMS`, recursive 1-layer/2-layer suffix stripping including `("ушы", "уші")`), `AutoFSTInducer` (Option A `-сы/-сі` consonant-final disambiguation and 2-stack/3-stack chains), `FSTSentinel` (`DEVOICED_LOAN_CODAS` assimilation), and `CONFIRMED_NATIVE_SPEAKER_VERDICTS` were hardened and re-run cleanly from reset v2 state across all `7` batches (`342` verified comments) in `data/social_staged_v2`.

### Pre-Hardening vs. Post-Hardening Comparison

| Metric | Pre-Hardening (`2026-11-14T06:29Z`) | Post-Hardening (`2026-11-14T14:24Z`) | Observed Change |
| :--- | :---: | :---: | :---: |
| Promoted Roots Count | 45 | 12 | -33 (-73.3%) |
| Confirmed Loanwords | 8 | 12 | +4 |
| Confirmed Native / Clipped False Positives | 37 | 0 | -37 (eliminated) |
| Loanword Precision | 17.8% (8/45) | 100.0% (12/12) | +82.2 pp |
| Pending Native Review (`stem_audit`) | 45 (pre-audit) | 0 | 0 unreviewed |
| Pending Buffer Candidates (`buffer_native_leak_count`) | 510 | 388 (0 guard-blocked leaks) | -122 |
| Baseline Static OOV Stem Occurrences (`oov_stems_before`) | 2785 | 2098 | -687 (expanded native root coverage) |
| Post-Overlay OOV Stem Occurrences (`oov_stems_after`) | 2489 (-296, -10.63%) | 2048 (-50, -2.38%) | -441 total remaining OOV |
| Social Human FPR ($\tau = 0.2500$) | 0.2047 -> 0.2018 | 0.2047 -> 0.2018 | Preserved (-0.0029) |
| Mean Dynamic Gate Weight ($g$) | 0.5526 -> 0.5526 | 0.5526 -> 0.5525 | -0.0001 |
| 500-Doc Shadow ROC-AUC (`after`) | 0.8803 | 0.8800 | No regression |
| 500-Doc Shadow FPR@95%TPR (`after`) | 0.5440 | 0.5440 | Unchanged |
| Shadow Benchmark Quarantined Stems | 4 (`көрсет`, `шық`, `отыр`, `тұр`) | 0 | -4 (zero native leakage) |
| `zero_regression_verified` | True | True | Verified |

### Key Hardening Outcomes

- **Zero Native False Positives (`37 -> 0`):** All 37 native/clipped false positives from the pre-hardening run (plus 4 shadow-quarantined native verbs) were blocked before buffer entry and promotion.
- **Rescued Social-Media Loanwords (`12/12` Confirmed):** Option A `-сы/-сі` disambiguation rescued `адрес` (`адресімен`, `адресті`), `DEVOICED_LOAN_CODAS` rescued `лимонад` (`лимонадтары`, `лимонадтарын`), multi-stack peeling collapsed `клиенттер` into canonical `клиент`, and clean replay promoted `барбершоп`, `заказ`, `пост`, and `стил` (assimilated stem of `'стиль'` where Kazakh drops trailing `'ь'` before vowel suffixes in `'стилімді'`/`'стилі'`).
- **Audit Artifacts:** Full per-stem context snippets, guard checks, and confirmed native-speaker verdicts (`confirmed_loanword = 12`, `confirmed_native_false_positive = 0`, `pending_native_review = 0`) are recorded in [data/native_speaker_stem_audit_v2.json](../../data/native_speaker_stem_audit_v2.json) and [2026-11-14-track1-v2-stem-audit.md](2026-11-14-track1-v2-stem-audit.md).

