# Full-Stack API, Gradio Studio Telemetry & Thesis Manuscript Integration Design

**Date:** 2026-11-12  
**Author:** Daulet Anekesh  
**Supervisor:** Prof. Bin Guo (Northwestern Polytechnical University)  
**Status:** Approved for Implementation

---

## 1. Context & Problem Statement

Following the completion of:
- **Phase 1:** ONNX INT8 Quantized Dual-Stream Engine (`models/document_detector.py`)
- **Phase 2:** 5-Family Multi-Generator Profiler & Unseen Calque Detector (`models/generator_profiler.py`)
- **Phase 3:** Deep Linguistic Signatures & SVG Radar Fingerprints (`models/pattern_prober.py`, `models/generator_viz.py`)
- **Phase 4:** 5-Genre Cross-Domain Robustness Benchmark across 500 documents (`models/domain_calibrator.py`, `scripts/evaluate_cross_domain.py`)
- **Track 1:** Automated Continuous Learning Loop (`models/fst_sentinel.py`, `models/continuous_evaluator.py`, `scripts/run_continuous_learning.py`)

Three downstream surfaces remain out of sync with these core breakthroughs:
1. **REST API (`api/main.py`):** Currently a legacy 72-line stub lacking endpoints for unified dual-stream analysis, generator attribution, domain calibration, and live dynamic FST lexicon telemetry/hot-reloading.
2. **Gradio Studio UI & Hugging Face Space (`ui/highlighting.py`, `ui/app.py`, `hf_space/`):** Lacks a visual telemetry card and interactive hot-reload trigger for the Track 1 Continuous Learning Loop (`data/discovered_lexicon.json` and `data/continuous_learning_eval.json`), and `hf_space/` lacks synchronized data artifacts (`discovered_lexicon.json`, `continuous_learning_eval.json`).
3. **Master's Thesis Manuscript (`thesis/chapters/03_linguistic_foundation.tex` and `04_morpho_contrastive_detection.tex`):** Written prior to Phase 4 and Track 1; does not yet include the `ThreadsSentinel` continuous morphological induction methodology, the Before-vs-After adaptation table (`tab:continuous_learning_before_after`), or the Phase 4 5-Genre Cross-Domain Robustness Benchmark table (`tab:phase4_cross_domain_robustness`).

---

## 2. Architecture & Component Design

### 2.1 Component 1: Unified FastAPI Production Service (`api/main.py`)
- **Backward Compatibility:** Preserves existing `GET /health`, `POST /predict`, `POST /explain`, and `POST /v1/verify` endpoints so all legacy tests in `api/test_api.py` continue to pass.
- **New Production Endpoints:**
  - `POST /v1/analyze`:
    - Request schema `AnalyzeRequest`: `text: str` (non-empty), `domain: Optional[str] = "news"`.
    - Runs `ONNXDualStreamDetector` (falling back defensively to `OfflineHeuristicDetector`), `DomainCalibrator`, and `DynamicFSTOverlay`.
    - Returns `AnalyzeResponse`:
      - `document_ai_probability: float`
      - `verdict: str`
      - `calibrated_threshold: float`
      - `mean_dynamic_gate: float`
      - `morphological_stream_weight: float`
      - `domain: str`
      - `generator_profile: Dict[str, Any]`
      - `discovered_roots_matched: List[str]`
      - `active_discovered_lexicon_size: int`
  - `GET /v1/lexicon/status`:
    - Returns `LexiconStatusResponse` containing `active_root_count`, `promoted_roots` (sorted list of root keys from `DynamicFSTOverlay.custom_lexicon`), `pending_buffer_size` (from `data/sentinel_buffer.json` if present), and `latest_evaluation_delta` (from `data/continuous_learning_eval.json` if present).
  - `POST /v1/lexicon/reload`:
    - Calls `detector.reload_discovered_lexicon()` and returns the refreshed `LexiconStatusResponse`.

### 2.2 Component 2: Gradio Continuous Learning Card & HF Space Synchronization (`ui/highlighting.py`, `ui/app.py`, `hf_space/`)
- **HTML Renderer (`ui/highlighting.py`):**
  - Add `render_continuous_learning_card(eval_data: Optional[Dict[str, Any]] = None, lexicon_data: Optional[Dict[str, Any]] = None, lang: str = "en") -> str`.
  - Renders a clean, zero-emoji dark-mode academic telemetry card displaying:
    - Active Promoted Stems count and badge list (`билет`, `жиіркеніш`, `мазақ`, `ниет`, `официант`, `сөйле`, `сөйлеу`, `қайнат`, `қалдыр`, `қонақ`).
    - Before-vs-After Social OOV Stem Reduction (`360 -> 332`, `-7.78%`).
    - Dynamic Morphology Gate Shift ($\Delta g = -0.0189$, $1 - g: 0.3820 \rightarrow 0.4009$).
    - Phase 4 500-Doc Shadow Benchmark Guard badge (`ROC-AUC: 1.0000 | Zero Regression: PASS`).
- **UI Wiring (`ui/app.py`) & HF Space Bundle (`hf_space/`):**
  - Expose `load_continuous_learning_telemetry()` and `reload_ui_discovered_lexicon(lang: str)` in `ui/app.py`.
  - Sync `ui/highlighting.py`, `ui/app.py`, `data/discovered_lexicon.json`, and `data/continuous_learning_eval.json` into `hf_space/`.

### 2.3 Component 3: Master's Thesis Manuscript Enrichment (`thesis/chapters/`)
- **Chapter 3 (`thesis/chapters/03_linguistic_foundation.tex`):**
  - Add Section `\section{Continuous Morphological Lexicon Induction via ThreadsSentinel}` (`\label{sec:threads_sentinel_induction}`) detailing the 7-stage active induction pipeline (AI contamination gate, affix peeling, voiceless coda assimilation check, morphophonological stem restoration, persistent cross-batch buffer, `RegressionGuard`, and shadow benchmark verification) along with Table `\ref{tab:continuous_learning_before_after}`.
- **Chapter 4 (`thesis/chapters/04_morpho_contrastive_detection.tex`):**
  - Add Subsection `\subsection{Phase 4 Five-Genre Cross-Domain Robustness Benchmark}` (`\label{subsec:phase4_five_genre_benchmark}`) with Table `\ref{tab:phase4_cross_domain_robustness}` reporting performance across `news`, `academic`, `official_legal`, `fiction_literature`, and `social_casual` ($N=500$, $\tau=0.9980$, aggregate ROC-AUC $= 1.0000$, FPR@95\%TPR $= 0.0000$, 5-family attribution $= 100.0\%$).
- **Compilation & Verification (`tests/test_dissertation_compilation.py`):**
  - Add unit assertions verifying the presence and cross-referencing of `\label{sec:threads_sentinel_induction}`, `\label{tab:continuous_learning_before_after}`, and `\label{tab:phase4_cross_domain_robustness}` with zero placeholders, zero decorative emojis, and clean XeLaTeX compilation.

---

## 3. Global Constraints
- Strictly zero decorative emojis in source code, UI HTML, CLI output, or LaTeX manuscript files.
- All user-supplied or dynamic text rendered in HTML must be sanitized via `html.escape(..., quote=True)`.
- `aist2026/paper.tex` must remain untouched (`git diff origin/main..HEAD -- aist2026/paper.tex` must be empty).
- Every task follows strict Test-Driven Development (write failing test -> verify failure -> implement minimal code -> verify pass -> commit).
