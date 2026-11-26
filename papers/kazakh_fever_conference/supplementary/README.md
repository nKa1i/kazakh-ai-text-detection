# Kazakh-FEVER Benchmark & Evaluation Suite

**Supplementary Material for ACL ARR Submission**  
*Under double-blind peer review. All identifying author and institutional metadata have been scrubbed in compliance with ACL/ARR reviewing policies.*

---

## 1. Overview

This supplementary material package provides the standalone evaluation code, reproduction scripts, and an anonymized representative sample split for the **Kazakh-FEVER** fact verification benchmark, as reported in the conference manuscript.

The package enables reviewers to:
1. Verify the exact mathematical formulations and evaluation protocols for hybrid retrieval, morpheme-aware NLI verification, and 2D Trust Matrix scoring.
2. Reproduce all benchmark tables reported in the manuscript:
   - Clean & Orthographic/Morphological Stress Retrieval ($N = 32$ over 152 passages; RRF $k_0 \in \{10, 30, 60, 100\}$ sensitivity).
   - Single-run 9-model Fact Verification Benchmark on the locked held-out test split ($N = 141$: 61 Supported, 33 Refuted, 47 Hard NEI) with exact $k/141$ integer counts.
   - Morphological Feature Tier Ablations ($N = 141$) and 2D Trust Matrix Quadrant Partition ($N = 241$: Q1=166, Q2=27, Q3=45, Q4=3).
3. Execute empirical verification and morphological feature ablation directly on the provided sample benchmark split (`sample_kazakh_fever_3k.jsonl`, $N = 150$) without requiring external GPU infrastructure.

---

## 2. Archive Contents

| File | Description |
| :--- | :--- |
| `README.md` | Complete documentation, environment specifications, data dictionary, and reproduction instructions. |
| `evaluate_fever.py` | Standalone, zero-dependency Python 3.10+ evaluation script computing IR, NLI ($k/141$), ablation, and 2D Trust Matrix metrics in ASCII, LaTeX, or JSON. |
| `sample_kazakh_fever_3k.jsonl` | 150-sample balanced diagnostic evaluation split (50 Supported, 50 Refuted, 50 Hard NEI) in Cyrillic UTF-8 encoding. |

---

## 3. Environment & Requirements

### Standalone Evaluation Environment (Minimal)
`evaluate_fever.py` operates entirely within the Python 3.10+ standard library (`json`, `math`, `re`, `argparse`, `pathlib`, `collections`, `typing`).

### Full Model Training & GPU/ONNX Inference Environment (Optional)
- PyTorch >= 2.1.0, Transformers >= 4.35.0, ONNX Runtime >= 1.17.0, Scikit-learn >= 1.3.0, NumPy >= 1.24.0.

---

## 4. Curation Funnel & Benchmark Data Dictionary

In the full **Kazakh-FEVER** curation workflow, 3,000 generated candidate claim-evidence pairs were audited by three native Kazakh computational linguists (20% double-annotated: Cohen's $\kappa = 0.84$, Fleiss' $\kappa = 0.81$), producing **914 verified gold pairs** across 71 articles in 8 domains (638 Train / 135 Dev / 141 Test), alongside 1,000 cross-domain synthetic social media claims and 32 orthographic/morphological retrieval stress queries.

Each record in `sample_kazakh_fever_3k.jsonl` ($N = 150$) contains:

| Field Name | Type | Description |
| :--- | :--- | :--- |
| `id` | `string` | Unique sample identifier (e.g., `kz_fever_sample_001`). |
| `claim` | `string` | Cyrillic Kazakh assertion to be verified. |
| `evidence_text` | `string` | Ground-truth evidence sentence (Supported/Refuted) or high-overlap (>85%) candidate sentence (Hard NEI). |
| `gold_label` | `string` | Verification verdict: `SUPPORTED`, `REFUTED`, or `NOT ENOUGH INFO`. |
| `evidence_doc_id` | `string` | Knowledge corpus passage identifier. |
| `distortion_type` | `string` | Controlled semantic or morphological perturbation category. |

---

## 5. Reproduction Instructions

```bash
# Display all manuscript tables and run empirical verification on the 150-claim sample split
python evaluate_fever.py

# Individual tables
python evaluate_fever.py --table retrieval
python evaluate_fever.py --table verification
python evaluate_fever.py --table ablation
python evaluate_fever.py --table sample

# Export publication-ready LaTeX booktabs or machine-readable JSON
python evaluate_fever.py --format latex
python evaluate_fever.py --format json --output benchmark_results.json
```

---

## 6. Anonymity & Compliance

All author names, institutional affiliations, email addresses, usernames, and identifying metadata have been scrubbed in accordance with ACL ARR double-blind review requirements.
