# Dissertation Empirical Claims & Reproducibility Audit Report

**Date:** 2026-11-12  
**Scope:** Sub-Project 1: Empirical Claims & Reproducibility Audit  
**Target Chapters:** Chapters 3, 4, 5, and 6 (`thesis/chapters/03_*.tex` - `06_*.tex`)

---

## 1. Executive Summary

- **Total Empirical Tables Audited:** 9
- **Verdict Breakdown:** `{"SYNTHETIC_OR_CIRCULAR": 2, "DISCREPANT_ARTIFACT": 4, "REPRODUCIBLE_WITH_KAGGLE_RUN": 2, "PARTIALLY_VERIFIED": 1}`
- **Silent ONNX Heuristic Fallback Active:** `True`

---

## 2. Model Weights & Inference Engine Audit

### 2.1 ONNX Detector Weights

| Relative Path | Exists | Size (Bytes) |
| :--- | :--- | ---: |
| `models/weights/model_quantized.onnx` | `False` | 0 |
| `models/weights/model.onnx` | `False` | 0 |
| `hf_space/models/weights/model_quantized.onnx` | `False` | 0 |

### 2.2 PyTorch Checkpoints (Inspected via `zipfile`/`pickletools`)

| Relative Path | Exists | Size (Bytes) | Has Dual-Stream Gate | Inferred Architecture |
| :--- | :--- | ---: | :--- | :--- |
| `output/best_ours_morpho_verifier.pt` | `True` | 333,858,619 | `False` | `MorphoVerifier_SingleStream_NLI` |
| `kaggle_runner/output/output/best_ours_morpho_verifier.pt` | `True` | 333,858,619 | `False` | `MorphoVerifier_SingleStream_NLI` |

---

## 3. Dataset Provenance & Sample Size Matrix

| Dataset File | Exists | Row Count | Unique Texts | Duplicate Rate | Label Distribution |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `dataset_package/data/train.csv` | `True` | 8,848 | 156 | 98.24% | `{"1": 4424, "0": 4424}` |
| `dataset_package/data/test.csv` | `True` | 67 | 66 | 1.49% | `{"0": 34, "1": 33}` |
| `dataset_package/data/ood_test.csv` | `True` | 1,317 | 91 | 93.09% | `{"0": 567, "1": 750}` |
| `data/cross_domain_benchmark.json` | `True` | 500 | 500 | 0.00% | `{"1": 250, "0": 250}` |
| `data/kazakh_aigc_paired_2k.json` | `True` | 2,000 | 1,070 | 46.50% | `{"0": 1000, "1": 1000}` |
| `data/kaz_mage_eval_6k.json` | `True` | 6,000 | 1,788 | 70.20% | `{"0": 2000, "1": 4000}` |
| `data/kaz_multi_domain_train_6k.json` | `True` | 6,000 | 5,070 | 15.50% | `{"0": 3000, "1": 3000}` |
| `data/kazakh_fever_train.jsonl` | `True` | 638 | 599 | 6.11% | `{"not_enough_info": 210, "supports": 274, "refutes": 154}` |
| `data/kazakh_fever_dev.jsonl` | `True` | 135 | 134 | 0.74% | `{"refutes": 33, "not_enough_info": 44, "supports": 58}` |
| `data/kazakh_fever_test.jsonl` | `True` | 141 | 138 | 2.13% | `{"not_enough_info": 47, "refutes": 33, "supports": 61}` |
| `data/kazakh_knowledge_corpus.jsonl` | `True` | 152 | 152 | 0.00% | `{"unknown": 152}` |

---

## 4. Heuristic Regex Marker Leakage & Template Repetition Audit

| Dataset File | Total | AI Hit Rate (`AI_MARKERS`) | Human Hit Rate (`AI_MARKERS`) | Unique 4-Gram Ratio | Circular / Template Flag |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `data/cross_domain_benchmark.json` | 500 | 100.00% | 6.80% | 0.1916 | `True` |
| `data/kazakh_aigc_paired_2k.json` | 2,000 | 11.40% | 14.70% | 0.7444 | `False` |
| `data/kaz_mage_eval_6k.json` | 6,000 | 62.88% | 50.60% | 0.0181 | `True` |
| `dataset_package/data/train.csv` | 8,848 | 17.52% | 25.02% | 0.0086 | `True` |
| `dataset_package/data/ood_test.csv` | 1,317 | 26.67% | 26.46% | 0.0538 | `True` |

---

## 5. Track 1 (`ThreadsSentinel`) Lexicon Promotion Audit

- **Total Promoted Roots (`data/discovered_lexicon.json`):** 10 (`билет, жиіркеніш, мазақ, ниет, официант, сөйле, сөйлеу, қайнат, қалдыр, қонақ`)
- **Single-Post Fast-Track Promotions (`distinct_posts == 1`):** 7 (`билет, жиіркеніш, мазақ, ниет, официант, қайнат, қонақ`)
- **Multi-Post Promotions (`distinct_posts >= 2`):** 3 (`сөйле, сөйлеу, қалдыр`)
- **Standard Native Kazakh Stems Promoted as Novel:** 8 (`жиіркеніш, мазақ, ниет, сөйле, сөйлеу, қайнат, қалдыр, қонақ`)
- **Genuine Borrowed / Commercial Stems:** 2 (`билет, официант`)

---

## 6. Thesis Table-by-Table Verdict & Remediation Matrix

| Table Label | Chapter (Line) | Claimed N | Verdict | Diagnosis | Remediation Sub-Projects & Action |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `tab:continuous_learning_before_after` | `03_linguistic_foundation.tex:488` | 29 | **SYNTHETIC_OR_CIRCULAR** | Shadow benchmark ROC-AUC (1.0000) and gate shift (0.6180 -> 0.5991) were computed via OfflineHeuristicDetector (onnx_fallback_active=True). Of 10 promoted roots, 7 had distinct_posts=1 and 8 are native Kazakh words. | **Sub-Project 3, Sub-Project 4, Sub-Project 5:** Enforce min_distinct_posts >= 2 and expanded native root filtering in ThreadsSentinel, have a native speaker verify promoted roots, and re-evaluate gate shift with real ONNX Dual-Stream weights. |
| `tab:in_domain_results` | `04_morpho_contrastive_detection.tex:310` | 4,000 | **DISCREPANT_ARTIFACT** | Caption claims N=4,000 held-out test set, whereas dataset_package/data/test.csv has 67 rows (train.csv has 8848 rows). Short FP count for KazRoBERTa (Hybrid FST) is 30 in table vs 36 in statistical_evaluation_summary.json. | **Sub-Project 2, Sub-Project 3, Sub-Project 4, Sub-Project 5:** Restore or rebuild the full held-out test split in KazAI-Bench v2, train/export the Dual-Stream ONNX model on Kaggle T4, and report exact test metrics with 95% bootstrap confidence intervals. |
| `tab:ood_transfer_matrix` | `04_morpho_contrastive_detection.tex:356` | N/A | **REPRODUCIBLE_WITH_KAGGLE_RUN** | dataset_package/data/ood_test.csv contains 1317 rows across {'Consumer Reviews': 317, 'Formal News': 500, 'Wikipedia': 500}, matching N=1,317, but lacks the 4th 'Social Media (Code-Switched)' genre label in the CSV and needs trained Dual-Stream weights. | **Sub-Project 2, Sub-Project 3, Sub-Project 4, Sub-Project 5:** Include verified human Threads social comments and multi-LLM generations in the OOD evaluation suite and re-score with the trained Dual-Stream ONNX detector. |
| `tab:phase4_cross_domain_robustness` | `04_morpho_contrastive_detection.tex:400` | N/A | **SYNTHETIC_OR_CIRCULAR** | Circular template benchmark: 100.0% of AI texts in data/cross_domain_benchmark.json contain exact regex phrases from OfflineHeuristicDetector.AI_MARKERS (unique 4-gram ratio=0.1916), and evaluation ran on the regex heuristic fallback. | **Sub-Project 2, Sub-Project 3, Sub-Project 4, Sub-Project 5:** Replace cross_domain_benchmark.json with KazAI-Bench v2 (real pre-2022 human texts + unseen Kaggle LLM generations with zero template marker injection) and evaluate with the real ONNX Dual-Stream detector. |
| `tab:logo_evaluation` | `04_morpho_contrastive_detection.tex:433` | 2,000 | **REPRODUCIBLE_WITH_KAGGLE_RUN** | data/kazakh_aigc_paired_2k.json exists on disk with 2000 samples (1,000 Human + 1,000 Qwen-2.5-7B), and metrics match data/morpho_contrastive_benchmark_results.json, but trained Model 1-5 checkpoints/ONNX weights are not saved in models/weights/. | **Sub-Project 3, Sub-Project 4, Sub-Project 5:** Re-run the 5-stage LOGO ablation on Kaggle T4, archive the trained Dual-Stream checkpoint and ONNX export, and report both fixed (tau=0.5) and validation-calibrated metrics. |
| `tab:dataset_stats` | `05_factual_verification_and_fever.tex:72` | N/A | **PARTIALLY_VERIFIED** | The Strict Release Subset row (638 train + 135 dev + 141 test = 914 total) matches on-disk JSONL files bit-for-bit. However, the 'Target 3K Benchmark (1,000 / 1,000 / 1,000 = 3,000)' row is a future target (data/kazakh_fever_3k_generated.jsonl also has 914 lines). | **Sub-Project 5:** Frame Kazakh-FEVER truthfully around the 914 verified claim-evidence pairs in the manuscript text and present 3K as a future expansion target rather than an already-annotated corpus. |
| `tab:retrieval_results` | `05_factual_verification_and_fever.tex:315` | 250,000 | **DISCREPANT_ARTIFACT** | Metric values match data/retrieval_benchmark_results_full.json (98.0%, 98.7%, 99.3%, 99.0% Recall@1), but caption claims N=250,000 knowledge passages while data/kazakh_knowledge_corpus.jsonl has 152 passages. | **Sub-Project 5:** Update caption and prose in Chapter 5 to report the exact number of indexed knowledge passages on disk (152) and the exact number of evaluated queries. |
| `tab:verification_results` | `05_factual_verification_and_fever.tex:340` | 141 | **DISCREPANT_ARTIFACT** | Table values (Ours: 82.6% Acc, 82.1% F1) match data/verification_benchmark_results.json, but conflict with data/kaggle_gpu_finetuned_benchmark_results.json (where Ours scored 44.7% Acc, 39.1% Macro-F1 and mBERT-base scored 59.6% Acc on the 141-sample test set). | **Sub-Project 4, Sub-Project 5:** Evaluate output/best_ours_morpho_verifier.pt directly on data/kazakh_fever_test.jsonl (N=141) to determine actual checkpoint performance, and update Table 5.3 with verified empirical numbers. |
| `tab:ablation_results` | `05_factual_verification_and_fever.tex:371` | 141 | **DISCREPANT_ARTIFACT** | data/ablation_results.json contains conflicting entries: top-level keys match the table (82.6% -> 72.1%), while the nested 'ablation_results' object records 33.3% accuracy and 30.5% Macro-F1 across all 6 rows. | **Sub-Project 4, Sub-Project 5:** Re-run the 16-D morphological feature ablation with the verified NLI model on data/kazakh_fever_test.jsonl and replace hardcoded values in data/ablation_results.json and Table 5.4. |

---

## 7. Scalar & Prose Claim Discrepancies

| Claim ID | Location | Manuscript Claim | On-Disk Artifact Value | Status | Remediation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ch3_token_inflation_mbert` | `thesis/chapters/03_linguistic_foundation.tex:167 & 257` | Eq. (3.3) states R_mBERT = 3.82 and R_XLM-R = 3.48; line 257 states reduction from 3.48 to 2.204 (36.65%). | mBERT mean_tw_raw=3.476 (mean_tw_fst=2.202, reduction=36.65%); XLM-RoBERTa mean_tw_raw=2.461 (reduction=10.51%). | **DISCREPANT** | Sub-Project 5: Align Chapter 3 Eq. (3.3) and line 257 with exact values from data/token_inflation_results.json (mBERT 3.476 -> 2.202, -36.65%; XLM-R 2.461 -> 2.202, -10.51%). |
| `ch4_mcnemar_short_fp` | `thesis/chapters/04_morpho_contrastive_detection.tex:343` | KazRoBERTa short review false positives drop from 53 to 30 (-43.21%, chi2 = 21.04, p = 0.000004). | contingency_matrix=[[827, 0], [17, 36]], chi2=15.0588, p=0.000104211945158089 (53 -> 36 FPs, 17 discordant). | **DISCREPANT** | Sub-Project 4 & 5: Recompute McNemar test on held-out KazAI-Bench v2 predictions and report exact discordant counts, chi2, and p-value. |
| `ch5_knowledge_corpus_250k` | `thesis/chapters/05_factual_verification_and_fever.tex:49 & 313` | Reference knowledge repository E comprises 250,000 encyclopedic passage chunks. | On-disk JSONL contains 152 passage chunks. | **DISCREPANT** | Sub-Project 5: Clarify in Chapter 5 that the bundled repository release contains the 152 gold-linked encyclopedic passages for offline reproduction, or index a full Kazakh Wikipedia dump if claiming a large-scale corpus. |
