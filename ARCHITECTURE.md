# Repository Architecture & AI-Implementer Guide

This document maps module ownership, single-source-of-truth boundaries, benchmark artifact registries, and verification workflows so contributors and coding assistants can locate, edit, and validate code without scanning the full tree.

---

## 1. Canonical Directory & Module Ownership

| Directory / File | Responsibility | Canonical Status / Notes |
| :--- | :--- | :--- |
| `fst_analyzer.py` | 83-rule deterministic Kazakh FST analyzer (nominal case/possessive/plural + verbal tense/person/negation/verbalizer + loanwords) | **Single source of truth.** `api/fst_analyzer.py` re-exports this module; `hf_space/fst_analyzer.py` is synced via `scripts/sync_hf_space.py`. |
| `src/auto_fst/` | Auto-FST v2 orthographic/phonological normalizer (`normalizer.py`, `phonology.py`), dynamic overlay (`overlay.py`), lexicon induction (`inducer.py`, `guard.py`), and stem auditing (`stem_audit.py`) | **Canonical.** Runtime files (all except `stem_audit.py`) mirror to `hf_space/auto_fst/`. |
| `models/` | Inference detectors (`document_detector.py`, `heuristic_detector.py`, `morpho_contrastive_detector.py`), NLI verifier (`morpho_nli_verifier.py`), calibrators/profilers, ONNX export/quantization, and deployed INT8 ONNX weights (`models/weights/`) | **Canonical inference layer.** `models/kazakh_tokenizer.py` re-exports `src/models/kazakh_tokenizer.py`. Deployed subset mirrors to `hf_space/models/`. |
| `src/models/` | Training-time architectures & pipelines: deterministic tokenizer (`kazakh_tokenizer.py`), contextual backbone (`contextual_backbone.py`), teacher cache (`teacher_cache.py`), and dual-stream trainer (`dual_stream_trainer.py`) | **Canonical training layer.** `src/models/kazakh_tokenizer.py` mirrors directly to `hf_space/models/kazakh_tokenizer.py`. |
| `verification/` | End-to-end Kazakh-FEVER verification & 2D Trust Matrix engine: claim extraction, corpus store (`knowledge_store.py`), lightweight BM25/overlap retriever (`retriever.py`), NLI verifier (`nli_verifier.py`), trust scorer (`trust_scorer.py`), and orchestrator (`verifier.py`) | **Canonical runtime verification engine.** Mirrors in full to `hf_space/verification/`. |
| `src/retrieval/` | Web-scale & benchmark hybrid retriever (`hybrid_retriever.py`: FST-stemmed BM25 + dense `mContriever`/`BGE-M3` via Reciprocal Rank Fusion) | **Canonical benchmark retriever.** Separate from lightweight CPU-only `verification/retriever.py` used in the Gradio/HF demo. |
| `kaz_mage/` | Long-document `SentencePreservingChunker`, `DocumentAggregator` (Top-K risk), and `DomainStratifiedSampler` | **Canonical.** Mirrors in full to `hf_space/kaz_mage/`. |
| `kaz_raid/` | Adversarial, morphological, orthographic, code-switching, and semantic perturbation generators | Benchmark stress-testing only (not deployed to `hf_space/`). |
| `src/bench/` | Dataset construction, leakage gates (`leakage_gate.py`), formal augmentation, text hygiene, and multi-LLM builders | Dataset engineering pipelines. |
| `src/audit/` | Claim extraction and artifact-consistency verification (`artifact_verifier.py`, `latex_claim_extractor.py`) | Paper/thesis numerical consistency auditing. |
| `src/scrapers/` | Kazakh language filtering and social media harvesting utilities | Data collection utilities. |
| `api/` | FastAPI production service (`main.py`), lazy-loading legacy KazRoBERTa wrapper (`model.py`), `morpheme_tokenizer.py`, and thin `fst_analyzer.py` re-export | Container built from repo root (`docker-compose.yml` -> `api/Dockerfile`). `api/morpheme_tokenizer.py` mirrors to `hf_space/morpheme_tokenizer.py`. |
| `ui/` | Bilingual (Kazakh / English) 4-tab Gradio dashboard (`app.py`, `highlighting.py`, `presets.py`, `file_loader.py`, `sentence_analyzer.py`, `linguistic_explainer.py`) | **Canonical UI.** Mirrors in full to `hf_space/ui/`. Container built from repo root (`ui/Dockerfile`). |
| `hf_space/` | Self-contained Hugging Face Spaces deployment bundle (`app.py`, `README.md`, `requirements.txt` + 52 mirrored files) | **Never hand-edit mirrored files directly.** Edit canonical source and run `python scripts/sync_hf_space.py --sync`. |
| `data/` | Tracked benchmark datasets (`.jsonl`, `.csv`), evaluation result JSONs, lexicons, and generated LaTeX tables | Read-only reference artifacts for benchmarks & papers. |
| `scripts/` | Reproducible training, evaluation, benchmarking, HF deployment (`push_to_hf.py`), and mirror sync (`sync_hf_space.py`) CLIs | Entrypoints runnable from repo root. |
| `tests/` | Automated unit, integration, API, UI, bundle, and hygiene regression tests (`pyproject.toml` configures `testpaths = ["tests"]`, `pythonpath = ["."]`) | All 111 tracked test modules. |

---

## 2. Single-Source-of-Truth & Mirror Invariants

1. **Automated HF Space Parity:** Run `python scripts/sync_hf_space.py --check` before every commit. If canonical files under `fst_analyzer.py`, `api/morpheme_tokenizer.py`, `src/auto_fst/`, `src/models/kazakh_tokenizer.py`, `kaz_mage/`, `models/`, `ui/`, `verification/`, or `data/` change, run `python scripts/sync_hf_space.py --sync`.
2. **FST Generalization Rule:** All morphophonological rules in `src/auto_fst/` must generalize algorithmically without hardcoding benchmark tokens. `DynamicFSTOverlay` and `RussianLayoutNormalizer` must preserve >= 95% stem accuracy, >= 95% boundary F1, and >= 94% exact segmentation on `data/kaz_autofst_gold_benchmark.jsonl`.
3. **Hygiene Guardrails:** Enforced by `tests/test_repo_hygiene_and_parity.py` and `.git/hooks/pre-commit`:
   - Zero UTF-8 BOMs (`U+FEFF`) in tracked `.py` files.
   - Zero hardcoded local user home paths or author handles in tracked code/JSONs.
   - `api.fst_analyzer.AdvancedKazakhFSTAnalyzer` is identical (`is`) to root `fst_analyzer.AdvancedKazakhFSTAnalyzer`.
   - `api.model` loads weights lazily and never calls `sys.exit()` on import.

---

## 3. Benchmark & Paper-Table Data Registry

| Paper / README Table | Ground-Truth Artifact(s) in `data/` | Primary Script(s) |
| :--- | :--- | :--- |
| Auto-FST v2 Gold Benchmark (`160` native-audited tokens) | `kaz_autofst_gold_benchmark.jsonl`, `kaz_autofst_benchmark_results.json`, `native_speaker_stem_audit_v2.json` | `scripts/evaluate_autofst_benchmark.py` |
| 6-Model Tokenizer Fragmentation (`N = 914` claims) | `real_tokenizer_fertility_audit.json`, `token_inflation_results.json` | `scripts/calculate_token_inflation.py` |
| Web-Scale 50,152-Passage Wikipedia Retrieval | `webscale_retrieval_benchmark_50k.json`, `same_query_retrieval_benchmark.json`, `open_corpus_50k_top5_test141.json` | `scripts/run_retrieval_benchmark.py` |
| Kazakh-FEVER Gold Corpus & 5-Fold Group CV (`N = 914`) | `kazakh_fever_train.jsonl`, `kazakh_fever_dev.jsonl`, `kazakh_fever_test.jsonl`, `kazakh_fever_group5fold_914.json`, `kazakh_knowledge_corpus.jsonl` | `scripts/train_nli_verifier.py`, `scripts/evaluate_fever_checkpoint.py` |
| Multi-Paradigm Encoders & 5-Fold CV Results | `p2a_encoders_cv_results.json`, `kaggle_nli_benchmark_v2_results.json`, `table2_verification_main_results.tex` | `scripts/train_nli_verifier.py`, `scripts/run_verification_benchmark.py` |
| FST-Grounded LLMs & Qwen2.5-7B QLoRA (`N = 141` + `Stress400`) | `p2b_fst_llms_qlora_results.json`, `kazakh_fever_morpho_stress_400.jsonl`, `kazakh_fever_silver_morpho_1800.jsonl`, `kaggle_llm_baselines_n141_results.json` | `scripts/run_verification_benchmark.py` |
| Held-Out 2D Trust Matrix (`Trust-400`) & Social Media (`1,000`) | `kazakh_2d_trust_benchmark_400.jsonl`, `p3_2d_trust_400_results.json`, `kazakh_social_media_ai_1k.jsonl`, `local_group5fold_and_social1k_audit.json` | `scripts/build_social_media_benchmark.py`, `scripts/run_verification_benchmark.py` |
| KazAI-Bench v2 Dual-Stream Detector & INT8 ONNX Student | `kazai_bench_v2_train.csv`, `kazai_bench_v2_test.csv`, `kazai_bench_v2_cross_domain.json`, `dual_stream_v2_training_summary.json`, `onnx_cpu_benchmark_results.json`, `statistical_evaluation_v2.json` | `scripts/train_and_export_dual_stream_onnx.py`, `scripts/benchmark_onnx_inference.py`, `scripts/evaluate_statistical_significance.py` |
| Long-Doc (`Kaz-MAGE`) & Adversarial (`Kaz-RAID`) | `kaz_mage_eval_6k.json`, `kaz_mage_benchmark_results.json`, `kaz_raid_benchmark_results.json`, `longdoc_splicing_and_gate_results.json` | `scripts/evaluate_kaz_mage.py`, `scripts/evaluate_kaz_raid.py`, `scripts/evaluate_longdoc_splicing_and_gate_study.py` |

---

## 4. Standard Verification Commands

```bash
# 1. Fast hygiene + HF Space parity gate (< 5s)
python scripts/sync_hf_space.py --check
python -m pytest tests/test_repo_hygiene_and_parity.py tests/test_sync_hf_space.py -v

# 2. Core FST + verification + API regression check
python -m pytest tests/test_auto_fst_*.py tests/test_autofst_gold_benchmark.py tests/test_kazakh_fever.py tests/test_trust_scorer.py tests/test_api_v1_analyze_and_lexicon.py -v

# 3. Full tracked test suite (uses pyproject.toml testpaths & norecursedirs)
python -m pytest
```

---

## 5. Monolith Navigation Map & Deferred Phase 2 Backlog

To keep edits surgical and prevent context blowup, use these line anchors when modifying the five largest modules:

- **`ui/app.py` (3,024 lines):**
  - `L102-L150`: Theme (`get_apple_notion_theme`)
  - `L151-L910`: Bilingual i18n copy & layout styling dictionaries
  - `L911-L1452`: Morpheme extraction, detector init, methodology markdown, continuous-learning telemetry
  - `L1455-L2263`: Event handlers (`handle_analyze_document`, `handle_verify_document`, `run_full_analysis_logic`, `switch_ui_language`)
  - `L2307-L3020`: Gradio 4-tab layout builder (`create_app`, `main`)
- **`ui/highlighting.py` (2,444 lines):**
  - `L1-L912`: `HEATMAP_CSS` and design tokens
  - `L913-L1562`: Detection heatmap, dynamic gate bar, confidence meter, summary & FST decomposition cards
  - `L1565-L2162`: 2D Trust Matrix plane, trust summary card, claims verification table
  - `L2168-L2444`: Auto-FST diff cards and continuous-learning telemetry card
- **`src/models/dual_stream_trainer.py` (1,483 lines):**
  - `L50-L359`: Stratified splitting, Youden calibration, evaluation helpers
  - `L362-L783`: `train_dual_stream_detector`
  - `L786-L1483`: `generate_dual_stream_kaggle_kernel` (self-contained Kaggle script template)
- **`scripts/train_and_export_dual_stream_onnx.py` (1,705 lines):**
  - `L46-L285`: Teacher loading, gate override wrapper, promotion criteria
  - `L288-L1257`: Validation sweep, v2 candidate training, ONNX export pipeline
  - `L1260-L1705`: Report rendering, distillation A/B trial, CLI parser
- **`scripts/train_nli_verifier.py` (1,578 lines):**
  - `L123-L479`: Label normalization, hard-distractor pair preparation, `ScikitNLIClassifier`
  - `L482-L1119`: `PyTorchNLIWrapper`, GPU training loop, dev/test evaluation
  - `L1122-L1578`: LaTeX Table 2 / ablation formatters and CLI entrypoint

### Scoped Phase 2 Backlog (Deferred Until After ARR Review Freeze)
1. Split `ui/app.py` into `ui/i18n.py`, `ui/handlers.py`, and `ui/layout.py`, and split `ui/highlighting.py` into `ui/styles.py` + `ui/cards/` (keeping `ui/app.py` and `ui/highlighting.py` re-exports for backward compatibility).
2. Extract the embedded Kaggle kernel template out of `src/models/dual_stream_trainer.py` into a separate template module.
3. Unify `src/models/` and `models/` naming or replace remaining manual `sys.path.insert` calls (81 files) once all callers run via editable package install (`pip install -e .`).
4. **Known Morphological Edge Case (Frozen for ARR Reproducibility):** In root `fst_analyzer.py`, `verbal_tenses` lists `'ады'` before `'ды'`, causing past-tense negated forms like `қанағаттанбады` to segment as `қанағаттанб -ады` rather than `қанағат -тан -ба -ды` (whereas participle forms like `қанағаттанбаған` segment correctly as `қанағат -тан -ба -ған`). Do not alter `fst_analyzer.py` rules until post-submission v3 so all published tables remain reproducible.
5. **Pre-Existing Full-Suite Test Caveats (Documented for Phase 2 Cleanup):**
   - `tests/test_kazai_bench_v2.py::test_build_kazai_bench_v2_passes_all_scientific_invariants` invokes `build_kazai_bench_v2(REPO_ROOT, offline=True)` directly against the live repo root, mutating `data/kazai_bench_v2_*` and recreating `kaggle_runner/`. Avoid running it without checking `git status` afterward until refactored to `tmp_path`.
   - `tests/test_calibrate_generator_profiler.py` calls `importlib.reload(models.generator_profiler)`, which causes `isinstance(..., GeneratorProfileResult)` in `tests/test_generator_profiler.py` to fail when both run in the same `pytest` process (passes cleanly standalone).
   - 7 legacy mock-mode tests (`tests/test_adversarial_loss.py` [2], `tests/test_supcon_loss.py` [2], `tests/test_train_multi_domain.py::test_multidomain_collator` [1], `tests/test_training_pipeline.py` [2]) assume PyTorch is uninstalled and fail when `torch` is present in the environment.
