# Kazakh AI Text Detection & Morphologically-Grounded Fact Verification

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch: 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![Live Demo: Hugging Face Spaces](https://img.shields.io/badge/Hugging%20Face-Live%20Spaces%20Demo-blueviolet.svg)](https://huggingface.co/spaces/nKa1i/kazakh-ai-text-detector)
[![GitHub Repository](https://img.shields.io/badge/GitHub-nKa1i%2Fkazakh--ai--text--detection-lightgrey.svg)](https://github.com/nKa1i/kazakh-ai-text-detection)

An open-source framework and benchmark suite for dual-axis document auditing in low-resource agglutinative languages. The system unifies **83-rule Kazakh FST / Auto-FST v2 morphological analysis**, **dual-stream AI text detection (`KazAI-Bench v2`, `2.11 MiB` INT8 ONNX)**, and **evidence-grounded factual verification (`Kazakh-FEVER`)** into an operational **2D Cartesian Trust Matrix** $(T_{\text{fact}}, T_{\text{gen}})$.

---

## Overview & Key Components

1. **83-Rule Shared Kazakh FST & Auto-FST v2:** Deterministic finite-state analyzer (`fst_analyzer.py`, `src/auto_fst/`) decomposing nominal case, possessive, plural, verbal tense/person/negation, and code-switched loanword suffixes, paired with orthographic/phonological normalization for informal Russian-keyboard text and consonant voicing alternations.
2. **Kazakh-FEVER Benchmark (`data/`):** **914** human-verified gold claim-evidence pairs curated from 3,000 candidates by three native Kazakh computational linguists (Cohen's $\kappa = 0.84$; split into **638 train / 135 dev / 141 held-out test**) grounded in a self-contained **152-passage** curated encyclopedic index (Kazakh Wikipedia & Factcheck.kz), complemented by **1,000** cross-domain social media claims and a **32-claim** orthographic/morphophonological retrieval stress split. Under our **Hard NEI** protocol, ungrounded claims preserve $>$85% lexical overlap while shifting evidential, modal, temporal, or quantifier operators.
3. **16-D Morpho-Gated NLI Verifier (`verification/`):** Couples morpheme-stemmed BM25 + dense `mContriever` via Reciprocal Rank Fusion ($k_0 = 60$) with a 16-dimensional morphotactic feature vector covering polarity/negation mismatch, calendar/year clashes, evidentials/modals, FST root Jaccard overlap, and entity/case agreement.
4. **Dual-Stream Morpho-Gated AI Detector (`models/`, `src/`):** Fuses `KazRoBERTa` contextual embeddings, 83-rule FST segmentation signals, and 21-D stylometric features through a dynamic sigmoid gate, distilled into a `2.11 MiB` INT8 ONNX student (`12.78 ms` CPU latency) trained on `KazAI-Bench v2`.
5. **Interactive Gradio Dashboard & FastAPI Service (`ui/`, `api/`, `hf_space/`):** Bilingual (Kazakh / English) forensic dashboard with sentence-level heatmaps, morphological FST decomposition tables, `Kaz-MAGE` cross-domain telemetry, per-claim 16-D diagnostic drawers, and a live 2D Trust Matrix HUD.

- **Live Hugging Face Spaces Demo:** [https://huggingface.co/spaces/nKa1i/kazakh-ai-text-detector](https://huggingface.co/spaces/nKa1i/kazakh-ai-text-detector)

---

## 2D Cartesian Trust Matrix

Treating AI authorship and factual veracity independently either penalizes factually accurate LLM syntheses or misses human-written misinformation. We project every document onto $\mathcal{T} = [-1, 1] \times [0, 1]$ using Factual Veracity $T_{\text{fact}} = P(\textsc{Supported} \mid c, E) - P(\textsc{Refuted} \mid c, E)$ and Generative Authenticity $T_{\text{gen}} = 1 - P(\text{AI-Generated} \mid c)$:

$$\mathcal{T}(x) = \sqrt{\frac{1}{2}\left(\max(0, T_{\text{fact}})^2 + T_{\text{gen}}^2\right)}$$

| Quadrant | Region | Category | Empirical Share ($N = 241$) | Operational Routing |
| :---: | :---: | :--- | :---: | :--- |
| **Q1** | $T_{\text{fact}} \ge 0,\; T_{\text{gen}} \ge 0.5$ | **Verified Human Fact** | **166 / 241 (68.9%)** | Grounded human prose; cleared for dissemination. |
| **Q2** | $T_{\text{fact}} < 0,\; T_{\text{gen}} \ge 0.5$ | **Human Misinformation** | **27 / 241 (11.2%)** | Human-authored falsehood; routed to editorial fact-check without false AI flags. |
| **Q3** | $T_{\text{fact}} \ge 0,\; T_{\text{gen}} < 0.5$ | **Factual AI Synthesis** | **45 / 241 (18.7%)** | Factually grounded LLM summary; published with AI disclosure rather than false rejection. |
| **Q4** | $T_{\text{fact}} < 0,\; T_{\text{gen}} < 0.5$ | **Hallucinatory AI Disinformation** | **3 / 241 (1.2%)** | Synthetic fabrication / hallucination; flagged for quarantine. |

Mean composite trust score across the $N = 241$ combined evaluation set (`141` FEVER test + `100` five-genre cross-domain texts): **$\mathcal{T}(x) = 0.6455$**. Joint 2D routing resolves **48/241 (19.9%)** provenance-blind 1D fact-checking decisions (45 Q3 + 3 Q4) and **72/241 (29.9%)** misrouted 1D AI-detector decisions (45 falsely flagged Q3 + 27 missed Q2 human falsehoods).

---

## Verified Empirical Benchmarks

### 1. Same-Query Evidence Retrieval (`152` Curated Passages, `facebook/mcontriever-msmarco` vs. BM25 vs. Hybrid RRF)

All five retrievers are evaluated head-to-head on identical queries over `data/kazakh_knowledge_corpus.jsonl` (`152` curated passages), recorded in [`data/same_query_retrieval_benchmark.json`](data/same_query_retrieval_benchmark.json). Hybrid RRF ($k_0 \in \{10, 30, 60, 100\}$) is invariant across all tested $k_0$ values on both clean and stress splits.

| Retriever / Regime | R@1 (%) | R@3 (%) | R@5 (%) | MRR |
| :--- | :---: | :---: | :---: | :---: |
| *Clean Verifiable Gold Claims ($N = 613$; Held-out Test $N = 94$ R@5 $= 100.0\%$)* | | | | |
| BM25 (Standard Surface) | 90.38 | 99.02 | 99.51 | 0.9461 |
| BM25 (Legacy FST v1) | 92.82 | 99.18 | 99.51 | 0.9583 |
| BM25 (Auto-FST v2) | 92.99 | **99.67** | **99.67** | 0.9619 |
| `mContriever` (Dense, `facebook/mcontriever-msmarco`) | 92.01 | **99.67** | **99.67** | 0.9573 |
| **Hybrid RRF (Auto-FST v2 + Dense, $k_0 = 60$)** | **93.31** | **99.67** | **99.67** | **0.9638** |
| *Orthographic & Morphological Stress Split ($N = 32$, Identical Queries)* | | | | |
| BM25 (Standard Surface) | 40.62 | 84.38 | 87.50 | 0.6104 |
| BM25 (Legacy FST v1) | 53.12 | 84.38 | 90.62 | 0.6979 |
| BM25 (Auto-FST v2) | **65.62** | 90.62 | **96.88** | 0.7969 |
| &nbsp;&nbsp;*Auto-FST v2 — Morphophonological ($n = 16$)* | *50.00* | *81.25* | *93.75* | *0.6875* |
| &nbsp;&nbsp;*Auto-FST v2 — Russian-Keyboard Noisy ($n = 16$)* | ***81.25*** | ***100.00*** | ***100.00*** | ***0.9062*** |
| `mContriever` (Dense) | **65.62** | **93.75** | **96.88** | 0.7979 |
| &nbsp;&nbsp;*`mContriever` — Morphophonological ($n = 16$)* | ***56.25*** | ***93.75*** | *93.75* | ***0.7500*** |
| &nbsp;&nbsp;*`mContriever` — Russian-Keyboard Noisy ($n = 16$)* | *75.00* | *93.75* | *100.00* | *0.8458* |
| **Hybrid RRF (Auto-FST v2 + Dense, $k_0 = 60$)** | **65.62** | **93.75** | **96.88** | **0.8047** |
| &nbsp;&nbsp;*Hybrid RRF — Morphophonological ($n = 16$)* | ***56.25*** | *87.50* | *93.75* | *0.7344* |
| &nbsp;&nbsp;*Hybrid RRF — Russian-Keyboard Noisy ($n = 16$)* | *75.00* | ***100.00*** | ***100.00*** | *0.8750* |

### 2. Fact Verification on Locked Kazakh-FEVER Held-Out Test Split (`N = 141`)

All metrics below reflect single-run evaluation on `data/kazakh_fever_test.jsonl` (`61` Supported, `33` Refuted, `47` Hard NEI), recorded in [`data/verification_benchmark_results.json`](data/verification_benchmark_results.json) and [`data/kaggle_llm_baselines_n141_results.json`](data/kaggle_llm_baselines_n141_results.json):

| Model | Hits ($k/141$) | Accuracy (%) | Macro-F1 (%) | Strict FEVER (%) | Hard NEI F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (BM25 + Surface Overlap) | 70 / 141 | 49.65 | 43.93 | 49.65 | 25.81 |
| `XLM-RoBERTa-base` (Fine-tuned) | 70 / 141 | 49.65 | 44.90 | 49.65 | 46.20 |
| `mDeBERTa-v3-base-xnli` (Zero-shot) | 72 / 141 | 51.06 | 50.60 | 51.06 | **52.20** |
| `KazRoBERTa` (Fine-tuned) | 74 / 141 | 52.48 | 47.40 | 52.48 | 36.40 |
| `KazRoBERTa` + 16-D Gated Morpho | 75 / 141 | 53.19 | 47.90 | 53.19 | 36.10 |
| `mBERT-base` (Fine-tuned) | 78 / 141 | 55.32 | 52.40 | 55.32 | 48.30 |
| `mDeBERTa-v3-base-xnli` (Fine-tuned) | 78 / 141 | 55.32 | 50.70 | 55.32 | 46.20 |
| `XLM-RoBERTa-large-xnli` (Zero-shot, 560M) | 78 / 141 | 55.32 | 53.42 | 55.32 | 44.21 |
| **Ours (`mDeBERTa-v3-xnli` + 16-D Morpho)** | 79 / 141 | 56.03 | 51.96 | 56.03 | 45.83 |
| **Ours (Hybrid FST-BM25 + 16-D Morpho NLI)** | **80 / 141** | **56.74** | **55.13** | **56.74** | 47.31 |
| *`Qwen2.5-7B-Instruct` (Zero-shot 7B LLM reference)* | *90 / 141* | *63.83* | *60.72* | *63.83* | *56.31* |

*Note: `Qwen2.5-7B-Instruct` (FP16, $25\times$ parameter scale vs.\ our 278M encoder) still attains only `36.36%` (`12/33`) `REFUTED` recall, highlighting the difficulty of Kazakh morphological refutation and Hard NEI grounding.*

### 3. Morphological Tier Ablations (`N = 141`)

| Ablation Configuration | Hits ($k/141$) | Accuracy (%) | Macro-F1 (%) | Hard NEI F1 (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Ours (Full 16-D Morpho)** | **80 / 141** | **56.74** | **55.13** | **47.31** |
| $-$ Temporal / Year ($m_3$) | 76 / 141 | 53.90 | 51.21 | 47.31 |
| $-$ Negation Polarity ($m_0$--$m_2$) | 75 / 141 | 53.19 | 48.45 | 48.98 |
| Surface Overlap Baseline | 70 / 141 | 49.65 | 43.93 | 25.81 |
| $-$ FST Root Grounding ($m_9, m_{12}, m_{13}$) | 48 / 141 | 34.04 | 22.87 | 48.62 |

### 4. Dual-Stream AI Provenance Detector (`KazAI-Bench v2`)

* **Teacher (Dual-Stream Morpho-Gated `KazRoBERTa`):** **94.25%** test accuracy, **0.9823** ROC-AUC (`McNemar p = 0.000685` over semantic-only `90.50%`), calibrated at $T^* = 0.365$ ($\le 5\%$ formal FPR).
* **Distilled INT8 ONNX Student (`2.11 MiB`):** **85.25%** test accuracy, **0.9254** in-domain ROC-AUC, and **0.8970** five-genre OOD ROC-AUC at **12.78 ms** mean CPU inference latency.

---

## Quickstart & Code Examples

### Installation & Launching Services

```bash
git clone https://github.com/nKa1i/kazakh-ai-text-detection.git
cd kazakh-ai-text-detection

python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate
pip install -r hf_space/requirements.txt

# Launch the interactive 4-tab Gradio dashboard locally
python ui/app.py

# Or start containerized services via Docker Compose
docker-compose up
```

### Morphological FST Segmentation

```python
from fst_analyzer import AdvancedKazakhFSTAnalyzer

analyzer = AdvancedKazakhFSTAnalyzer()
sentence = "Қаныш Сәтбаев Жезқазған мыс кен орындарын зерттемеген."
print(analyzer.analyze_and_segment(sentence))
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

### Memory-Bounded Long-Document Chunking

```python
from kaz_mage.chunker import SentencePreservingChunker

chunker = SentencePreservingChunker(max_words=200, overlap_sentences=1)
with open("sample_report.txt", encoding="utf-8") as fh:
    chunks = chunker.chunk_document(fh.read())

print(f"Partitioned into {len(chunks)} abbreviation-guarded sentence chunks.")
```

### Running Benchmarks & Tests

```bash
# Run verification & 2D Trust Matrix benchmark script
python scripts/run_verification_benchmark.py

# Run full automated regression test suite
python -m pytest tests/
```

---

## Repository Structure

```text
kazakh-ai-text-detection/
├── api/                 # FastAPI backend endpoints & schemas
├── data/                # Curated Kazakh-FEVER, Auto-FST, KazAI-Bench v2 splits & benchmark JSONs
├── hf_space/            # Synchronized Hugging Face Spaces deployment bundle
├── kaz_mage/            # Long-document SentencePreservingChunker & Top-K risk aggregation
├── kaz_raid/            # Adversarial & code-switching stress perturbations
├── models/              # Dual-stream detector, Morpho-NLI verifier, ONNX export & weights config
├── scripts/             # Reproducible training, evaluation & HF deployment scripts
├── src/                 # Core Auto-FST v2 normalizers, feature extractors & training utilities
├── tests/               # Automated unit and integration test suite
├── ui/                  # Gradio 4-tab bilingual explainability dashboard
├── verification/        # Hybrid retriever, 16-D affix extractor, NLI & 2D Trust Matrix engine
├── fst_analyzer.py      # Shared 83-rule Kazakh FST analyzer
├── docker-compose.yml   # Local API/UI container orchestration
├── README.md            # Project documentation
└── LICENSE              # MIT License
```

---

## Citation

```bibtex
@inproceedings{kazakh_fever_2026,
  title     = {Kazakh-{FEVER}: A Morphologically-Grounded Fact Verification Benchmark and 2{D} Trust Matrix for Low-Resource Agglutinative Languages},
  author    = {Anonymous},
  booktitle = {ACL Rolling Review (ARR) Submission},
  year      = {2026},
  note      = {Under double-blind peer review}
}
```

---

## License

This project is licensed under the [MIT License](LICENSE).
