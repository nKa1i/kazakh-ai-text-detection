# Kazakh AI Text Detection & Morphologically-Grounded Fact Verification

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch: 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![Live Demo: Hugging Face Spaces](https://img.shields.io/badge/Hugging%20Face-Live%20Spaces%20Demo-blueviolet.svg)](https://huggingface.co/spaces/nKa1i/kazakh-ai-text-detector)
[![GitHub Repository](https://img.shields.io/badge/GitHub-nKa1i%2Fkazakh--ai--text--detection-lightgrey.svg)](https://github.com/nKa1i/kazakh-ai-text-detection)

An open-source framework and benchmark suite for dual-axis document auditing in low-resource agglutinative languages. The system unifies **83-rule Kazakh FST / Auto-FST v2 morphological analysis**, **dual-stream AI text detection (`KazAI-Bench v2`, `2.11 MiB` INT8 ONNX)**, and **web-scale evidence-grounded fact verification (`Kazakh-FEVER`)** into an operational **2D Cartesian Trust Matrix** $(T_{\text{fact}}, T_{\text{gen}})$.

---

## Overview & Key Components

1. **83-Rule Shared Kazakh FST & Auto-FST v2:** Deterministic finite-state analyzer (`fst_analyzer.py`, `src/auto_fst/`) decomposing nominal case, possessive, plural, verbal tense/person/negation, and code-switched loanword suffixes, paired with orthographic/phonological normalization (`98.75%` normalization accuracy and `100.0%` stem/segmentation/boundary F1 on 160 native-audited tokens).
2. **Kazakh-FEVER Benchmark & Zero-Leakage Suites (`data/`):**
   - **Gold Corpus:** **914** human-verified claim-evidence pairs curated from 3,000 candidates by three native Kazakh linguists (Cohen's $\kappa = 0.84$, Fleiss' $\kappa = 0.81$), evaluated under both the locked static split (**638 train / 135 dev / 141 test**) and strict **Article-Disjoint 5-Fold Stratified Group CV** (`data/kazakh_fever_group5fold_914.json`; zero article overlap).
   - **Web-Scale Retrieval Index:** **50,152** Kazakh Wikipedia passages (`wikimedia/wikipedia`, `20231101.kk` + 152 curated gold passages) evaluated across clean ($N = 613$; test $N = 94$) and expanded identical stress queries ($N = 314$).
   - **Strictly Separated Zero-Leakage Extensions:** `Silver-Morpho-1800` (train-only augmentation over 836 disjoint Wiki articles), `MorphoStress-400` (200 disjoint articles, 4 operator subtypes), held-out balanced `Trust-400` (100 Q1--Q4 across 6 domains), and `1,000` cross-domain social media claims across 5 platforms.
3. **Morpheme-Aware Encoders & FST-Grounded LLMs (`verification/`, `models/`):** Couples morpheme-stemmed BM25 + dense `mContriever` / `BGE-M3` via Reciprocal Rank Fusion ($k_0 = 60$) with 16-D morpho-gated encoders and deterministic `+83-Rule FST` morphological diffs for open-weights LLMs (`Qwen2.5-3B/7B/14B`, `Mistral-Nemo-12B`, and `Qwen2.5-7B + FST-Morpho QLoRA`).
4. **Dual-Stream Morpho-Gated AI Detector (`models/`, `src/`):** Fuses `KazRoBERTa` contextual embeddings, 83-rule FST segmentation signals, and 21-D stylometric features via a dynamic sigmoid gate (`KazAI-Bench v2` teacher: `94.25%` Acc / `0.9823` AUC; distilled `2.11 MiB` INT8 ONNX student: `85.25%` Acc / `0.9254` in-domain / `0.8970` OOD AUC at `12.78 ms` CPU latency).
5. **Interactive Gradio Dashboard & FastAPI Service (`ui/`, `api/`, `hf_space/`):** Bilingual (Kazakh / English) forensic dashboard with sentence-level heatmaps, FST decomposition tables, per-claim 16-D diagnostic drawers, and a live 2D Trust Matrix HUD.

- **Live Hugging Face Spaces Demo:** [https://huggingface.co/spaces/nKa1i/kazakh-ai-text-detector](https://huggingface.co/spaces/nKa1i/kazakh-ai-text-detector)

---

## Verified Empirical Benchmarks

### 1. Real 6-Model HuggingFace Tokenizer Fragmentation (`N = 914` Kazakh Claims)

Recorded in [`data/real_tokenizer_fertility_audit.json`](data/real_tokenizer_fertility_audit.json) over all 914 gold Kazakh claims, 30 verbal negation probes (`-ма/-ме/-ба/-бе/-па/-пе`), and 20 reportative evidential probes (`-ыпты/-іпті`):

| Model | KZ Tokens/Word | EN Tokens/Word | KZ / EN | Words $\ge 3$ Subwords | Negation Severed | Evidential Severed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `KazRoBERTa` (Monolingual) | **1.670** | 2.337 | **0.71x** | **13.33%** | 23.3% | 30.0% |
| `XLM-RoBERTa-base` / `BGE-M3` | 1.841 | 1.521 | 1.21x | 21.40% | 26.7% | 90.0% |
| `mDeBERTa-v3-base` | 2.179 | 1.553 | 1.40x | 30.16% | 26.7% | **10.0%** |
| `mBERT-base` | 2.549 | 1.411 | 1.81x | 48.29% | **16.7%** | 100.0% |
| `Qwen2.5-7B-Instruct` | 4.560 | 1.683 | 2.71x | 88.11% | 53.3% | 100.0% |

### 2. Web-Scale 50,152-Passage Kazakh Wikipedia Retrieval

Recorded in [`data/webscale_retrieval_benchmark_50k.json`](data/webscale_retrieval_benchmark_50k.json) across identical clean ($N = 613$; held-out test $N = 94$) and stress ($N = 314$) queries over 50,152 passages (`wikimedia/wikipedia`, `20231101.kk` + 152 gold passages):

| Retriever (50,152 Passages) | Clean R@1 ($N=613$) | Clean R@5 | Clean MRR | Stress R@1 ($N=314$) | Stress R@5 | Stress MRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 (Standard Surface) | 88.58 | 98.04 | 0.9287 | 48.73 | 65.61 | 0.5690 |
| BM25 (Legacy FST v1) | 91.52 | 98.37 | 0.9467 | 54.14 | 69.43 | 0.6191 |
| `mContriever` (Dense) | 87.44 | 98.53 | 0.9241 | 59.87 | 80.25 | 0.6924 |
| `BGE-M3` (Dense, 568M) | 81.89 | 98.86 | 0.8963 | 71.66 | 89.17 | 0.7976 |
| BM25 (Auto-FST v2, CPU-only) | **92.66** | 99.18 | **0.9565** | 76.43 | 91.72 | 0.8345 |
| Hybrid RRF (Auto-FST v2 + `mContriever`) | 91.68 | **99.51** | 0.9530 | 74.84 | **94.59** | 0.8298 |
| **Hybrid RRF (Auto-FST v2 + `BGE-M3`)** | 90.38 | 99.35 | 0.9483 | **80.25** | 94.27 | **0.8660** |

*Exact two-sided McNemar tests on 50K R@1: Auto-FST v2 vs. Surface BM25 ($p = 7.0 \times 10^{-5}$ clean; $p < 10^{-20}$ stress), Hybrid+mContriever vs. mContriever ($26:0$, $p < 10^{-7}$ clean; $51:4$, $p < 10^{-10}$ stress), Hybrid+BGE-M3 vs. BGE-M3 ($54:2$, $p < 10^{-12}$ clean; $35:8$, $p = 4.2 \times 10^{-5}$ stress).*

### 3. Multi-Paradigm Fact Verification, 5-Fold Gold CV, and LLM+FST Ablations

Recorded in [`data/p2a_encoders_cv_results.json`](data/p2a_encoders_cv_results.json) and [`data/p2b_fst_llms_qlora_results.json`](data/p2b_fst_llms_qlora_results.json):

| Model / Paradigm | Locked $N=141$ Acc (Hits) | Macro-F1 | Hard NEI F1 | RefRec | 50K Strict | `Stress400` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MiniCheck-Flan-T5-Large` | 29.08 (41/141) | 27.77 | 24.72 | 66.67 | --- | 49.50 |
| `BGE-Reranker-v2-m3` (568M) | 59.57 (84/141) | 56.43 | 56.86 | 36.36 | --- | 52.50 (0.0 NEI) |
| `mDeBERTa-v3-base-xnli` (FT Gold, 3-seed) | 61.94 $\pm$ 1.46 | 59.14 $\pm$ 2.14 | 53.61 | 51.52 | 63.83 | 79.17 |
| **Ours: `XLM-R-large` + 16-D Morpho (G+S, 3-seed)** | **63.59 $\pm$ 0.33** | **60.23 $\pm$ 0.32** | **54.95** | 51.52 | 63.12 | **99.67** |
| `Qwen2.5-3B-Instruct` (Vanilla -> +FST) | 58.16 -> 60.99 | 56.39 -> 60.44 | 46.8 -> 47.9 | 54.6 -> **69.7** | 58.2 -> 61.0 | 71.8 -> 97.5 |
| `Qwen2.5-7B-Instruct` (4-bit Van -> +FST) | 60.99 -> 58.16 | 57.14 -> 58.63 | 54.6 -> 50.0 | 30.3 -> 54.6 | 61.0 -> 58.2 | 83.8 -> 88.8 |
| `Qwen2.5-14B-Instruct` (4-bit Van -> +FST) | 56.74 -> 55.32 | 52.69 -> 56.19 | 56.1 -> 54.8 | 24.2 -> 54.6 | 56.7 -> 55.3 | 95.8 -> 92.5 |
| `Mistral-Nemo-12B` (4-bit Van -> +FST) | 60.28 -> 60.99 | 55.82 -> 56.18 | 42.0 -> 34.8 | 45.5 -> 54.6 | 60.3 -> 61.0 | 93.0 -> 98.0 |
| **Ours: `Qwen2.5-7B` + FST-Morpho QLoRA** | **71.63 (101/141)** | **68.69** | **64.00** | 48.48 | **71.63** | **99.25** |

**Article-Disjoint 5-Fold Gold CV ($N = 914$, zero article leakage):**
- `Surface Overlap Only`: `32.93%` (`301/914`, `16.79%` Macro-F1)
- `mDeBERTa-v3-base-xnli (Zero-shot)`: `51.20%` (`468/914`, `49.43%` Macro-F1)
- `XLM-RoBERTa-large-xnli (Zero-shot)`: `53.94%` (`493/914`, `51.79%` Macro-F1)
- `16-D Morpho GBDT` (CPU-only, 0 neural params): `55.80%` (`510/914`, `52.56%` Macro-F1)
- `mDeBERTa-v3-base-xnli (FT Gold)`: `58.42%` (`534/914`, `55.95%` Macro-F1)
- **`Ours: XLM-R-large + 16-D Morpho (Gold+Silver)`:** **`61.27%`** `[58.10, 64.44]` (`560/914`, **`58.59%` Macro-F1**, **`53.44%` Hard NEI F1**, McNemar $p = 6 \times 10^{-6}$ vs. zero-shot).

### 4. Held-Out Ground-Truth 2D Trust Matrix (`Trust-400`: 100 Q1--Q4)

Recorded in [`data/p3_2d_trust_400_results.json`](data/p3_2d_trust_400_results.json) over all 400 held-out documents of `KazAI-Bench v2 Test` across 6 domains (200 Human + 200 multi-family AI; ONNX AI ROC-AUC `0.9253`):

| System ($N = 400$) | Hits | 4-Quad Acc (%) | 4-Quad Macro-F1 (%) | Q1 / Q2 / Q3 / Q4 F1 | Asym. Cost (Lower is Better) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Independent 2D (Surface + Lexical AI) | 109 / 400 | 27.25 | 16.09 | 41.5 / 0.0 / 22.9 / 0.0 | 1.728 |
| 1D Fact-Checker Only ($T_{\text{fact}}$) | 169 / 400 | 42.25 | 28.18 | 51.0 / 61.7 / 0.0 / 0.0 | 0.760 |
| 1D AI Detector Only ($T_{\text{gen}}$) | 174 / 400 | 43.50 | 29.00 | 57.8 / 0.0 / 0.0 / 58.2 | 1.310 |
| **Shared-FST 2D Trust Matrix (Ours)** | **305 / 400** | **76.25** | **76.22** | **70.7 / 76.2 / 81.4 / 76.6** | **0.420** |

*Shared-FST 2D cuts asymmetric moderation cost by `44.7%` vs. 1D fact-checking ($p < 10^{-25}$), `67.9%` vs. 1D AI detection ($p < 10^{-20}$), and `75.7%` vs. Independent 2D ($p < 10^{-35}$). On the `1,000`-claim cross-domain social media audit across 5 platforms, the deployed ONNX student achieves `90.60%` AI recall with `100.0%` FST coverage.*

---

## Quickstart & Code Examples

### Installation & Launching Services

```bash
git clone https://github.com/nKa1i/kazakh-ai-text-detection.git
cd kazakh-ai-text-detection

python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate
pip install -r requirements.txt
# Or install as an editable package with API, UI, and test extras:
# pip install -e ".[api,ui,dev]"

# Launch the interactive 4-tab Gradio dashboard locally
python ui/app.py

# Or start containerized services via Docker Compose
docker compose up --build
```

### End-to-End Fact Verification & 2D Trust Scoring

```python
from verification.verifier import TrustworthyDocumentVerifier

verifier = TrustworthyDocumentVerifier()
doc = "Қаныш Сәтбаев 1934 жылы Жезқазған мыс кен орындарын ашты."
result = verifier.verify(doc, verifier_mode="morpho")

print(f"Factual Veracity:  T_fact = {result.t_fact:+.4f}")
print(f"Authenticity Axis: T_gen  = {result.t_gen:.4f}")
print(f"Composite Trust:   T(x)   = {result.composite_trust:.4f}")
print(f"Trust Quadrant:    {result.quadrant_code} ({result.quadrant_verdict})")
```

### Running Benchmarks & Tests

```bash
# Verify Hugging Face Spaces bundle parity
python scripts/sync_hf_space.py --check

# Run verification & 2D Trust Matrix benchmark script
python scripts/run_verification_benchmark.py

# Run automated regression test suite (configured via pyproject.toml)
python -m pytest
```

---

## Repository Structure

```text
kazakh-ai-text-detection/
├── api/                 # FastAPI backend endpoints, schemas & lazy legacy model wrapper
├── data/                # Kazakh-FEVER, 50K retrieval, 5-fold CV, Stress-400 & Trust-400 suites
├── hf_space/            # Synchronized Hugging Face Spaces bundle (managed by scripts/sync_hf_space.py)
├── kaz_mage/            # Long-document SentencePreservingChunker & Top-K risk aggregation
├── kaz_raid/            # Adversarial & code-switching stress perturbations
├── models/              # Dual-stream detector, Morpho-NLI verifier, ONNX export & weights config
├── scripts/             # Reproducible training, evaluation, HF sync & deployment scripts
├── src/                 # Core Auto-FST v2 normalizers, feature extractors, bench & training utilities
├── tests/               # Automated unit, integration, API, UI & hygiene test suite
├── ui/                  # Gradio 4-tab bilingual explainability dashboard
├── verification/        # Hybrid retriever, 16-D affix extractor, NLI & 2D Trust Matrix engine
├── fst_analyzer.py      # Shared 83-rule Kazakh FST analyzer
├── pyproject.toml       # Package metadata, optional extras & pytest configuration
├── requirements.txt     # Full reproducible development & evaluation requirements
├── ARCHITECTURE.md      # Module ownership, data-to-table registry & navigation guide
├── docker-compose.yml   # Local API/UI container orchestration
├── README.md            # Project documentation
└── LICENSE              # MIT License
```

---

## Citation

```bibtex
@inproceedings{kazakh_fever_2027,
  title     = {Kazakh-{FEVER}: A Morphologically-Grounded Fact Verification Benchmark and 2{D} Trust Matrix for Low-Resource Agglutinative Languages},
  author    = {Anonymous},
  booktitle = {ACL Rolling Review (ARR) Submission},
  year      = {2027},
  note      = {Under double-blind peer review}
}
```

---

## License

This project is licensed under the [MIT License](LICENSE).
