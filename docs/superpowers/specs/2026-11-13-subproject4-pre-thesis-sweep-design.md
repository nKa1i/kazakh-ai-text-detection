# Sub-Project 4 Design Specification: Pre-Thesis Full Sweep (Track 1 Hardening, Phase 4 Real-ONNX Evaluation, Kaggle T4 5-Stage Ablation & Chapter 5 FEVER Verification)

**Date:** 2026-11-13  
**Repository:** `kazakh-ai-text-detection`  
**Target Scope:** Sub-Project 4 of 5 (Defense Remediation Roadmap)  
**Status:** Draft for User Review

---

## 1. Problem Statement & Objectives

Sub-Projects 1–3 established the empirical claims audit (`docs/reports/2026-11-12-claims-audit.md`), replaced circular template datasets with strictly isolated `KazAI-Bench v2` (`data/kazai_bench_v2_{train.csv,test.csv,cross_domain.json}`), and trained/exported the active Dual-Stream ONNX model (`models/weights/model.onnx` & `model_quantized.onnx`, `ROC-AUC = 0.9098` test / `0.8800` cross-domain).

However, four empirical pipelines still rely on legacy heuristics, single-post fast-tracks, missing GPU runs, or unverified checkpoints before Chapters 3–5 of the thesis can be updated in Sub-Project 5:

1. **Track 1 (`AutoFSTSentinel` & `ContinuousLearningEvaluator`):**
   - `passes_morphophonological_promotion` in `models/fst_sentinel.py` still fast-tracks candidates on a single post (`distinct_posts == 1`), causing 7 of the 10 roots in `data/discovered_lexicon.json` to promote from 1 occurrence, and `RESERVED_NATIVE_ROOTS` allowed 8 standard native/inflected Kazakh roots (`қайнат`, `жиіркеніш`, `мазақ`, `қонақ`, `ниет`, `сөйле`, `сөйлеу`, `қалдыр`) to be recorded as novel inductions.
   - Only 29 verified comments exist in `data/threads_staged/`, and 2 of them overlap `data/kazai_bench_v2_cross_domain.json`.
   - `models/continuous_evaluator.py` defaults to `OfflineHeuristicDetector` and circular `data/cross_domain_benchmark.json` instead of `ONNXDualStreamDetector` and `data/kazai_bench_v2_cross_domain.json`.
2. **Phase 4 Cross-Domain & Statistical Significance (`scripts/evaluate_cross_domain_robustness.py`, `scripts/evaluate_statistical_significance.py`):**
   - `scripts/evaluate_cross_domain_robustness.py` defaults to `OfflineHeuristicDetector` (`tau = 0.9980`) and `data/cross_domain_benchmark.json` (giving fake `1.0000` ROC-AUC), lacks threshold sweeps calibrated for neural ONNX probabilities (`tau = 0.2500`), and has not been run on KazAI-Bench v2 generators (`Adaption-LLM-Kazakh`, `Alpaca-Kazakh-LLM`, `Qwen-2.5-7B-Instruct`).
   - `scripts/evaluate_statistical_significance.py` currently builds hardcoded `N = 4,000` contingency counts rather than running McNemar's test and 1,000-bootstrap 95% CIs on real `kazai_bench_v2_test.csv` predictions.
3. **Remote Kaggle Dual-T4 5-Stage `KazRoBERTa` Ablation:**
   - `kaggle_runner/kernels/dual_stream_trainer/kernel.py` is packaged for `gpu_t4_x2` (`dauletanekesh/kazakh-gpu-runner-nb`) and has not yet been executed on Kaggle GPUs to obtain full pretrained `KazRoBERTa` + `MorphemeEncoder` 5-stage ablation metrics and `teacher_logits_v2.json`.
4. **Chapter 5 Kazakh-FEVER Checkpoint Verification (`N = 141`):**
   - `output/best_ours_morpho_verifier.pt` (`kz-transformers/kaz-roberta-conversational`, `vocab=52000`, `classifier=[3, 784]`) has not been directly evaluated on `data/kazakh_fever_test.jsonl` ($N=141$) to resolve the discrepancy between `data/verification_benchmark_results.json` (`82.6%` Acc), `data/kaggle_gpu_finetuned_benchmark_results.json` (`44.7%` Acc), and `data/ablation_results.json` (`33.3%` Acc).

Sub-Project 4 executes all four workstreams cleanly with strict split isolation, zero decorative emojis, and zero modifications to `thesis/chapters/*.tex` or `aist2026/paper.tex`.

---

## 2. Workstream Architecture & File Map

### Workstream A: Track 1 Hardening, Native-Speaker Audit & Disjoint Social Expansion
- **Threshold & Guard Hardening:**
  - `models/fst_sentinel.py`: Update `passes_morphophonological_promotion` and `AutoFSTSentinel` to enforce `fast_track_min_posts: int = 2` and `fast_track_min_occurrences: int = 2` (raising the `voiceless_coda_assimilation` fast-track from 1 post / 1 occurrence to `>= 2` distinct posts and `>= 2` occurrences).
  - `src/auto_fst/guard.py`: Expand `RESERVED_NATIVE_ROOTS` with standard native/lexicalized roots identified in the audit (`қонақ`, `қайнат`, `қайна`, `жиіркеніш`, `жиіркен`, `мазақ`, `ниет`, `сөйле`, `сөйлеу`, `қалдыр`, `кешір`, `жағым`, `әдей`) and add an optional morphological verbal-noun/causative guard helper so inflectional duplicates of native lemmas do not promote as novel stems.
- **Native-Speaker Audit Artifacts (Preserving Sub-Project 1 Legacy Provenance):**
  - Keep `data/discovered_lexicon.json` untouched as the v1 historical snapshot audited in Sub-Project 1 (`tests/test_claims_auditor.py` and `/v1/analyze` compatibility).
  - Generate `data/native_speaker_stem_audit.json` and `docs/reports/2026-11-13-native-speaker-stem-audit.md` documenting all 10 v1 stems with exact source comments from `data/threads_staged/`, morphological segmentation, audit classification (`genuine_loanword` vs. `native_standard_or_inflected`), and reviewer sign-off fields.
- **Disjoint Social Corpus Expansion (`scripts/expand_social_batches.py`):**
  - Harvest fresh public Kazakh Threads posts/comments via `src/scrapers/threads_harvester.py` (with bounded network timeouts and graceful fallback if Threads blocks or yields few posts).
  - Curate verified non-overlapping Kazakh social comments from `data/raw_corpora_cache/reviews_2gis.csv` (`135` rows) and `data/raw_corpora_cache/mangi_nlp.jsonl` (`846` normalized-disjoint rows) alongside existing verified Threads comments.
  - Enforce cryptographic SHA-256 **and** whitespace/case-normalized exclusion against BOTH `data/kazai_bench_v2_test.csv` AND `data/kazai_bench_v2_cross_domain.json` (removing the 2 existing Threads items that overlapped `kazai_bench_v2_cross_domain.json` from the v2 induction corpus). Write isolated v2 batches into `data/social_staged_v2/`.
- **Real-ONNX Continuous Evaluator (`models/continuous_evaluator.py`, `scripts/run_continuous_learning.py`):**
  - Upgrade `ContinuousLearningEvaluator` to default to `ONNXDualStreamDetector` (calibrated threshold loaded from `models/weights/model_config.json`, `0.2500`) and `data/kazai_bench_v2_cross_domain.json`, updating `morpheme_tokenizer.fst` between `overlay_before` and `overlay_after` so genuine neural gate weights (`chunk.gate_value`) and probabilities reflect promoted FST roots.
  - Keep optional dependency injection for unit mocks and record outputs to v2 paths:
    - `data/discovered_lexicon_v2.json`
    - `data/sentinel_buffer_v2.json`
    - `data/sentinel_audit_v2.json`
    - `data/continuous_learning_eval_v2.json`
    - `docs/reports/2026-11-13-track1-continuous-learning-v2-report.md`

### Workstream B: Phase 4 Cross-Domain & McNemar Re-Evaluation on KazAI-Bench v2
- **Phase 4 Cross-Domain Runner (`scripts/evaluate_cross_domain_robustness.py`, `models/domain_calibrator.py`):**
  - Add ONNX-aligned threshold sweep grid `[0.10, 0.20, 0.25, 0.35, 0.50, 0.65, 0.80, 0.90]` alongside legacy grid support.
  - Default `run_cross_domain_evaluation` / CLI to `ONNXDualStreamDetector()` (`is_onnx_active == True`, `tau = 0.2500`) on `data/kazai_bench_v2_cross_domain.json` ($N=500$).
  - Evaluate and report honestly:
    - Aggregate & per-domain ROC-AUC, EER, FPR@95%TPR, Accuracy, Macro-F1, FPR@calibrated_tau, and transfer gap vs. `news`.
    - Open-set behavior of `MultiModelGeneratorProfiler` on `Adaption-LLM-Kazakh`, `Alpaca-Kazakh-LLM`, and `Qwen-2.5-7B-Instruct` (explicitly flagging mismatch/unseen-OOD rate rather than synthetic `100.0%` closed-set matching).
    - Write v2 outputs: `data/cross_domain_evaluation_v2.json` and `docs/reports/2026-11-13-phase4-cross-domain-v2-report.md`.
- **Statistical Significance on Held-Out `kazai_bench_v2_test.csv` (`scripts/evaluate_statistical_significance.py`):**
  - Add `evaluate_statistical_significance_v2(...)` comparing real inference predictions on `data/kazai_bench_v2_test.csv` ($N=400$) between Stream-1 Semantic-Only (`gate=1.0`, matching Sub-Project 3's exported PyTorch/ONNX ablation) and Full Dual-Stream (`dynamic gate`) at both `tau = 0.2500` and short-text subsets (`len(text) <= 80` chars / `< 12` words).
  - Compute exact McNemar contingency matrix, continuity-corrected $\chi^2$, $p$-value, and 1,000-bootstrap 95% CIs; write `data/statistical_evaluation_v2.json` and `docs/reports/2026-11-13-statistical-evaluation-v2-report.md`.

### Workstream C: Kaggle Dual-T4 5-Stage `KazRoBERTa` Ablation & Optional Teacher Refresh
- Push `kaggle_runner/kernels/dual_stream_trainer/` (`kernel.py` + `kernel-metadata.json`) via `kaggle kernels push` to `dauletanekesh/kazakh-gpu-runner-nb` (`gpu_t4_x2`).
- Monitor status until `complete` (or surface error details if quota/network interrupts) and download outputs (`kazai_bench_v2_5stage_ablation.json`, `teacher_logits_v2.json`) via `kaggle kernels output` into `data/kaggle_dual_stream_v2/`.
- Archive a clean summary comparison in `docs/reports/2026-11-13-kaggle-5stage-ablation-report.md`. If `teacher_logits_v2.json` validates cleanly without leakage and improves held-out calibration over standalone training, run `scripts/train_and_export_dual_stream_onnx.py` with teacher distillation and re-verify Phase 4 / Track 1; otherwise preserve standalone ONNX weights and report both Kaggle T4 and CPU ONNX numbers transparently.

### Workstream D: Chapter 5 Kazakh-FEVER Checkpoint Evaluation & 16-D Ablation (`N = 141`)
- Install `transformers` (+ `huggingface_hub`, `safetensors`) into Python 3.12 (`C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe`).
- Build `scripts/evaluate_fever_checkpoint.py` and testable helpers:
  - Load `output/best_ours_morpho_verifier.pt` into `MorphoNLIVerifier(backbone_name_or_path="kz-transformers/kaz-roberta-conversational", hidden_dim=768, morpho_dim=16, num_classes=3)` and verify strict `state_dict` load.
  - Evaluate directly on `data/kazakh_fever_test.jsonl` ($N=141$) using gold-linked / retrieved passages from `data/kazakh_knowledge_corpus.jsonl` via `scripts/run_verification_benchmark.py`.
  - Compute exact Accuracy, Macro-F1, Strict FEVER Score, Hard `NOT_ENOUGH_INFO` F1, and per-class confusion matrix across **all 6 ablation modes** by zero-masking the real 16-D feature groups at evaluation time (`Full Morpho Cross-Encoder`, `- Negation Alignment`, `- Temporal / Calendar Conflicts`, `- Evidentials & Epistemic Modals`, `- FST Root Analysis`, `Text-Only / Zero Morpho Features`), matching `MorphologicalAffixExtractor` dimensions (`0..2`, `3..4`, `5..8`, `9..13`, and all `0..15`).
  - Save verified results to `data/fever_checkpoint_eval_v2.json` and `docs/reports/2026-11-13-fever-checkpoint-eval-v2-report.md` (keeping legacy `data/ablation_results.json` read-only if checked by Sub-Project 1 tests, or adding a clearly labeled v2 artifact).

---

## 3. Data Isolation & Leak-Prevention Contract

1. **Zero Test/Cross-Domain Contamination in Track 1 Lexicon Induction:** Every comment entering `data/social_staged_v2/` MUST pass SHA-256 and lowercased-collapsed-whitespace exclusion against `data/kazai_bench_v2_test.csv` ($N=400$) and `data/kazai_bench_v2_cross_domain.json` ($N=500$).
2. **No Synthetic Template Injection:** All Phase 4, Track 1, Statistical, Kaggle 5-Stage, and FEVER evaluations run exclusively on uncontaminated real/multi-LLM datasets.
3. **Sub-Project 1 & API Backwards Compatibility:** Existing tests (`test_claims_auditor.py`, `test_api_v1_analyze_and_lexicon.py`, `test_kazai_bench_v2.py`) continue passing while `test_continuous_learning_loop.py` and `test_evaluate_cross_domain.py` are updated cleanly where they previously asserted `1.0000` regex outputs or `1`-post promotions.
4. **Immutable Manuscript Gate:** `thesis/chapters/*.tex` and `aist2026/paper.tex` remain untouched (`git diff -- <files>` empty) throughout Sub-Project 4.
5. **Zero Decorative Emojis:** Enforced across all new/modified `.py`, `.json`, `.md` files and tests.

---

## 4. Acceptance Gates & Testing Plan

- **Unit & Integration Suites (`tests/test_subproject4_pre_thesis_sweep.py` + updated `tests/test_fst_sentinel.py`, `tests/test_continuous_learning_loop.py`, `tests/test_evaluate_cross_domain.py`):**
  - `passes_morphophonological_promotion` rejects single-post voiceless coda candidates (`distinct_posts=1`) and requires `>= 2` distinct posts & `>= 2` occurrences.
  - `RegressionGuard` rejects all 8 native/inflected stems from the v1 audit (`қайнат`, `жиіркеніш`, `мазақ`, `қонақ`, `ниет`, `сөйле`, `сөйлеу`, `қалдыр`).
  - `scripts/expand_social_batches.py` achieves `0` SHA-256 and `0` normalized-text overlap with `kazai_bench_v2_test.csv` and `kazai_bench_v2_cross_domain.json`.
  - `ContinuousLearningEvaluator` and `evaluate_cross_domain_robustness.py` execute active `ONNXDualStreamDetector` (`is_onnx_active == True`, `_last_inference_backend == "onnx"`), verify genuine non-circular Cross-Domain ROC-AUC in `[0.75, 0.995]`, and produce valid McNemar + bootstrap CIs (`N=400`).
  - `evaluate_fever_checkpoint.py` unit-tested with mocked/lightweight state dict & real 16-D masking logic before running full `output/best_ours_morpho_verifier.pt` inference on `N=141`.
- **Empirical Verification Check:**
  - Inspect generated reports and JSON artifacts directly on disk (`continuous_learning_eval_v2.json`, `cross_domain_evaluation_v2.json`, `statistical_evaluation_v2.json`, `fever_checkpoint_eval_v2.json`, `kaggle_dual_stream_v2/` outputs, `native_speaker_stem_audit.json`).
  - Confirm full test suite passes with zero skips and empty diff on `thesis/chapters/` and `aist2026/`.
