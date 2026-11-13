# Sub-Project 3 Design Specification: Dual-Stream Model Training, Kaggle T4 Ablation & True ONNX Export

**Date:** 2026-11-12  
**Repository:** `kazakh-ai-text-detection`  
**Target Scope:** Sub-Project 3 of 5 (Defense Remediation Roadmap)  
**Status:** Approved for Implementation

---

## 1. Problem Statement & Motivation

Sub-Project 1 (`docs/reports/2026-11-12-claims-audit.md`) and codebase inspection identified three critical gaps in the neural detector pipeline:

1. **Missing ONNX Detector Weights & Silent Heuristic Fallback:**
   - Neither `models/weights/model_quantized.onnx` nor `models/weights/model.onnx` existed on disk.
   - Consequently, `ONNXDualStreamDetector` (`models/document_detector.py`) set `self.is_onnx_active = False` and silently delegated all inference to `OfflineHeuristicDetector` (`models/heuristic_detector.py`), reducing all downstream evaluations to regex phrase matching.
2. **Non-Deterministic Fallback Tokenization in `ONNXDualStreamDetector`:**
   - When `raw_tokenizer` was `None` (the default in local CPU environments without `transformers`), `ONNXDualStreamDetector._tokenize_text` mapped words via `(abs(hash(w)) % 1000) + 1`. Because Python's built-in `hash()` is salted with a random `PYTHONHASHSEED` per process, token IDs changed across Python invocations and collapsed vocabulary indices to `1..1000`.
3. **Absence of a Dual-Stream Checkpoint Trained on Non-Circular KazAI-Bench v2:**
   - The only `.pt` checkpoint on disk (`output/best_ours_morpho_verifier.pt`) was a single-stream Chapter 5 NLI verifier (`MorphoVerifier_SingleStream_NLI`), and legacy training scripts trained on `dataset_package/data/train.csv` (which had a `98.24%` duplicate rate).

**Sub-Project 3** resolves all three issues by:
1. Designing a **100% deterministic, zero-`transformers` Kazakh subword/lexical/affix tokenizer (`DeterministicKazakhTokenizer`)** fitted exclusively on `data/kazai_bench_v2_train.csv` ($N=1,600$).
2. Executing a **5-Stage `KazRoBERTa` + `MorphemeEncoder` Dual-Stream Ablation & Teacher Distillation Pipeline on Kaggle Dual Tesla T4 GPUs** (`kaggle_runner/kernels/dual_stream_trainer/`).
3. Training and exporting the **Unified Dual-Stream `MorphoContrastiveDetector` (`ContextualSemanticBackbone` + `MorphemeEncoder` + Dynamic Gated Fusion + `SupConLoss`)** to `models/weights/dual_stream_best.pt`, `models/weights/model.onnx` (FP32), and `models/weights/model_quantized.onnx` (INT8), activating the real ONNX neural inference path (`is_onnx_active == True`) on CPU.

---

## 2. Architecture & Component Decomposition

```
src/models/
├── __init__.py
├── kazakh_tokenizer.py          # Deterministic word + bigram + affix 3/4-gram + CRC32 tokenizer
├── contextual_backbone.py       # Multi-scale ContextualSemanticBackbone (Stream 1) for MorphoContrastiveDetector
└── dual_stream_trainer.py       # Stratified training, validation threshold calibration, ONNX export & Kaggle kernel builder
kaggle_runner/kernels/dual_stream_trainer/
├── kernel.py                    # Self-contained Kaggle Dual-T4 5-stage KazRoBERTa ablation + teacher logit exporter
└── kernel-metadata.json         # Kaggle CLI metadata targeting dauletanekesh/kazakh-gpu-runner-nb (gpu_t4_x2)
scripts/
└── train_and_export_dual_stream_onnx.py # CLI orchestrating training, ONNX FP32/INT8 export, parity check & report
models/weights/
├── dual_stream_best.pt          # Trained PyTorch Dual-Stream state_dict + metadata
├── model.onnx                   # Validated FP32 unified dual-stream ONNX graph
├── model_quantized.onnx         # Validated dynamic INT8 quantized ONNX graph
├── vocab.json                   # Deterministic vocabulary built strictly from kazai_bench_v2_train.csv
└── model_config.json            # Model hyperparameters & validation-calibrated decision threshold
data/
└── dual_stream_v2_training_summary.json # Machine-readable training, validation, test, cross-domain & latency metrics
docs/reports/
└── 2026-11-12-subproject3-dual-stream-onnx-report.md # Human-readable provenance & ablation report
tests/
└── test_dual_stream_onnx_pipeline.py # End-to-end TDD test suite for Sub-Project 3
```

---

## 3. Detailed Technical Design

### 3.1 `DeterministicKazakhTokenizer` (`src/models/kazakh_tokenizer.py`)
- **Strict Split Isolation:** Vocabulary construction (`fit_on_texts`) is restricted strictly to training texts from `data/kazai_bench_v2_train.csv` ($N=1,600$). Held-out `kazai_bench_v2_test.csv` and `kazai_bench_v2_cross_domain.json` are never inspected during vocabulary building.
- **Multi-Granularity Features (`vocab_size = 8192`):**
  - Reserved special tokens: `<PAD>: 0`, `<CLS>: 1`, `<SEP>: 2`, `<UNK>: 3`.
  - Lowercased lexical word tokens and punctuation symbols (`[а-яёәіңғүұқөһa-z0-9]+|[.,!?;:\-«»()]`).
  - Word suffix 3-grams and 4-grams (`{w[-3:]}$`, `{w[-4:]}$`) capturing Kazakh agglutinative case, possessive, plural, and verbal inflectional endings.
  - Adjacent word bigrams (`{w_i}_{w_{i+1}}`) capturing syntactic and discourse transitions without relying on hardcoded marker lists.
  - Unseen token fallback: `zlib.crc32(token.encode("utf-8")) % (vocab_size - 4) + 4`, guaranteeing bit-exact reproducibility across processes, operating systems, and `PYTHONHASHSEED` settings.

### 3.2 Dual-Stream Neural Architecture (`ContextualSemanticBackbone` + `MorphemeEncoder`)
- **Stream 1 — `ContextualSemanticBackbone` (`src/models/contextual_backbone.py`):**
  - Embeds `input_ids` (`[B, L_text]`) and positions (`0..max_pos-1`) into $\mathbb{R}^{B \times L \times d}$.
  - Applies local contextual 1D convolution (`kernel_size=3`, GELU) and single-head/multi-head contextual self-attention pooling combined with masked mean pooling to emit `.last_hidden_state` ($\mathbb{R}^{B \times L \times d}$), where index `[:, 0, :]` holds the document-level semantic representation $\mathbf{h}_{\text{sem}} \in \mathbb{R}^{B \times d}$.
- **Stream 2 — `MorphemeEncoder` (`models/morpho_contrastive_detector.py`):**
  - Consumes Auto-FST v2 `MorphemeTokenizer` ID sequences (`morph_ids` $\in \mathbb{Z}^{B \times L_{\text{morph}}}$, `vocab_size = 115`) and processes them through a Bidirectional `nn.TransformerEncoder` with masked mean pooling to produce $\mathbf{h}_{\text{morph}} \in \mathbb{R}^{B \times d}$.
- **Dynamic Gated Cross-Stream Fusion & Multi-Task Loss (`MorphoContrastiveDetector`):**
  $$\mathbf{g} = \sigma\left(\mathbf{W}_{\text{gate}} [\mathbf{h}_{\text{sem}}; \mathbf{h}_{\text{morph}}] + \mathbf{b}_{\text{gate}}\right), \quad \mathbf{h}_{\text{fused}} = \mathbf{g} \odot \mathbf{h}_{\text{sem}} + (1 - \mathbf{g}) \odot \mathbf{h}_{\text{morph}}$$
  $$\mathcal{L}_{\text{total}} = (1 - \alpha_{\text{kd}}) \mathcal{L}_{\text{CE}}(\mathbf{z}, y) + \alpha_{\text{kd}} T^2 \text{KL}\left(\sigma(\mathbf{z}_{\text{teacher}}/T) \parallel \sigma(\mathbf{z}/T)\right) + \lambda_{\text{supcon}} \mathcal{L}_{\text{SupCon}}(\mathbf{p}, y)$$
  where $\alpha_{\text{kd}} = 0.4$ when Kaggle T4 `KazRoBERTa` teacher logits are available on `train` and $\alpha_{\text{kd}} = 0.0$ in standalone mode.

### 3.3 Kaggle Dual-T4 5-Stage `KazRoBERTa` Ablation Kernel
- `kaggle_runner/kernels/dual_stream_trainer/kernel.py` embeds compressed `kazai_bench_v2_train.csv` ($N=1,600$), `kazai_bench_v2_test.csv` ($N=400$), and `kazai_bench_v2_cross_domain.json` ($N=500$).
- Runs 5 ablation configurations on Kaggle Dual Tesla T4 GPUs using `kz-transformers/kaz-roberta-conversational`:
  1. `KazRoBERTa Pure` (raw text, CE loss)
  2. `KazRoBERTa + Hybrid FST` (FST-segmented text, CE loss)
  3. `Single-Stream KazRoBERTa + SupCon` (raw text, $\text{CE} + 0.5\,\text{SupCon}$)
  4. `Dual-Stream KazRoBERTa + MorphemeEncoder (CE-Only)` ($\lambda_{\text{supcon}} = 0.0$)
  5. `Morpho-SupCon KazRoBERTa Full Dual-Stream` ($\lambda_{\text{supcon}} = 0.5$)
- Outputs `kazai_bench_v2_5stage_ablation.json` (in-domain test $N=400$, 5-genre cross-domain $N=500$, per-genre breakdown, length stratification, and McNemar's test) and `teacher_logits_v2.json` (out-of-fold / validation-calibrated teacher probabilities and gate weights on `train`).

### 3.4 True ONNX Export, Dynamic INT8 Quantization & `ONNXDualStreamDetector` Integration
- Exports the trained `MorphoContrastiveDetector` via `UnifiedDualStreamExportWrapper` (`models/export_onnx.py`) to `models/weights/model.onnx` (`opset_version=18`) and quantizes to `models/weights/model_quantized.onnx` (`models/quantize_onnx.py`), also syncing `hf_space/models/weights/model_quantized.onnx`.
- Updates `ONNXDualStreamDetector` (`models/document_detector.py`) to automatically load `DeterministicKazakhTokenizer` (`models/weights/vocab.json`) and `models/weights/model_config.json` when initialized with default paths, so `ONNXDualStreamDetector().is_onnx_active` is `True` out-of-the-box.

---

## 4. Scientific & Engineering Gates

1. **Active ONNX Execution:** `ONNXDualStreamDetector().is_onnx_active is True` and `inspect_model_artifacts(REPO_ROOT)["onnx_fallback_active_by_default"] is False`.
2. **Graph & Numerical Parity:** Both `model.onnx` and `model_quantized.onnx` pass `onnx.checker.check_model`, and mean absolute probability difference between PyTorch and INT8 ONNX across evaluation samples is `< 0.05`.
3. **CPU Latency:** Median single-document chunk inference latency (`P50`) on CPU is `< 25.0 ms`.
4. **Honest Non-Circular Generalization:**
   - On held-out `data/kazai_bench_v2_test.csv` ($N=400$): `0.80 <= ROC-AUC <= 0.995` (strictly non-trivial and non-1.0000 circular).
   - On 5-genre `data/kazai_bench_v2_cross_domain.json` ($N=500$): `0.75 <= ROC-AUC <= 0.995`, with non-degenerate dynamic gate activations (`std(gate_weight) > 0.005`).
5. **Global Constraints:** Zero decorative emojis, zero modifications to `aist2026/paper.tex` or `thesis/chapters/*.tex` in Sub-Project 3.
