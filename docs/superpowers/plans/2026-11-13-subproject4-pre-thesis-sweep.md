# Sub-Project 4: Pre-Thesis Full Sweep Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Harden Track 1 FST induction thresholds and native root guards with a native-speaker audit worksheet and leakage-free social corpus expansion, re-run Track 1 and Phase 4 + held-out McNemar evaluations on KazAI-Bench v2 using the active Dual-Stream ONNX detector, execute the Kaggle Dual-T4 5-stage `KazRoBERTa` ablation kernel, and evaluate `output/best_ours_morpho_verifier.pt` + 6-mode morphological ablation on `data/kazakh_fever_test.jsonl` (`N=141`).

**Architecture:** Decouple hardened v2 artifacts (`*_v2.json` / `data/social_staged_v2/`) from Sub-Project 1 baseline snapshot files (`data/discovered_lexicon.json`, `data/cross_domain_benchmark.json`) so existing audit and API tests stay valid while all Track 1 and Phase 4 evaluation defaults switch to `ONNXDualStreamDetector` (`tau = 0.2500`) and `data/kazai_bench_v2_cross_domain.json`. Run Kaggle Dual-T4 `KazRoBERTa` training/ablation remotely in parallel with local CPU `h_cls`-cached `MorphoNLIVerifier` evaluation on Kazakh-FEVER (`N=141`).

**Tech Stack:** Python 3.12 (`C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe`), PyTorch 2.15, ONNX Runtime 1.31, HuggingFace `transformers`, `scipy` (McNemar chi2), `numpy`, `kaggle` CLI 2.2.3, `pytest`.

## Global Constraints

- **Python Environment:** Always execute commands and `pytest` with `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe`.
- **Zero Decorative Emojis:** No decorative emojis in any Python file, test, JSON, CSV, or Markdown report.
- **Manuscript Invariance:** Never edit any file under `thesis/chapters/` or `aist2026/`.
- **Legacy Audit Compatibility:** Never overwrite or corrupt `data/discovered_lexicon.json` or `data/cross_domain_benchmark.json` so Sub-Project 1 (`tests/test_claims_auditor.py`) and API (`/v1/analyze`) contracts stay intact; emit all Sub-Project 4 hardened artifacts to `*_v2` destinations.
- **Zero Split Leakage:** Any text added to `data/social_staged_v2/` MUST pass both exact SHA-256 and whitespace/case-normalized exclusion against `data/kazai_bench_v2_test.csv` and `data/kazai_bench_v2_cross_domain.json`.

---

### Task 1: Track 1 Sentinel Hardening, Native Root Guard, Native-Speaker Audit & Disjoint Social Expansion

**Files:**
- Modify: `src/auto_fst/guard.py:21-76`
- Modify: `models/fst_sentinel.py:72-116,153-195,301-348,432-450`
- Create: `src/auto_fst/stem_audit.py`
- Create: `scripts/expand_social_batches.py`
- Test: `tests/test_fst_sentinel.py`, `tests/test_subproject4_track1.py`

**Interfaces:**
- Produces:
  - `passes_morphophonological_promotion(stem, entry, min_distinct_posts=3, min_distinct_affixes=2, allow_end_of_batch_paradigm=False, fast_track_min_posts=2, fast_track_min_occurrences=2) -> Tuple[bool, str]`
  - `AutoFSTSentinel(..., fast_track_min_posts: int = 2, fast_track_min_occurrences: int = 2)`
  - `RegressionGuard.is_inflected_native_variant(candidate_root: str) -> bool`
  - `build_native_speaker_stem_audit(lexicon_path, staged_dir, output_json_path, output_md_path) -> Dict[str, Any]`
  - `build_disjoint_social_batches(staged_dir, reviews_csv, mangi_jsonl, test_csv, cross_domain_json, output_dir, fetch_live_threads=False) -> Dict[str, Any]`

- [ ] **Step 1: Write failing tests for hardened fast-track thresholds, native root guard, audit export, and disjoint social batch builder**

Create `tests/test_subproject4_track1.py`:

```python
# -*- coding: utf-8 -*-
import csv
import hashlib
import json
import os
import re
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.fst_sentinel import AutoFSTSentinel, passes_morphophonological_promotion
from src.auto_fst.guard import RESERVED_NATIVE_ROOTS, RegressionGuard
from src.auto_fst.stem_audit import build_native_speaker_stem_audit
from scripts.expand_social_batches import build_disjoint_social_batches

EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u26ff\u2700-\u27bf\ufe0f]")


def test_single_post_voiceless_fast_track_rejected_and_two_post_accepted():
    single_post_entry = {
        "posts": {"p1"},
        "affixes": {"тан"},
        "count": 1,
        "harmony": "hard",
        "coda": "voiceless",
    }
    ok_single, rule_single = passes_morphophonological_promotion("официант", single_post_entry)
    assert ok_single is False
    assert rule_single == ""

    two_post_entry = {
        "posts": {"p1", "p2"},
        "affixes": {"тан"},
        "count": 2,
        "harmony": "hard",
        "coda": "voiceless",
    }
    ok_two, rule_two = passes_morphophonological_promotion("официант", two_post_entry)
    assert ok_two is True
    assert rule_two == "voiceless_coda_assimilation"


def test_regression_guard_blocks_all_8_mispromoted_native_stems():
    guard = RegressionGuard()
    mispromoted_native = [
        "қайнат", "жиіркеніш", "мазақ", "қонақ",
        "ниет", "сөйле", "сөйлеу", "қалдыр",
    ]
    for stem in mispromoted_native:
        ok, reason = guard.validate_candidate(stem)
        assert ok is False, f"Native stem '{stem}' must be blocked by RegressionGuard"
        assert "native" in reason.lower() or "inflected" in reason.lower()


def test_build_native_speaker_stem_audit_exports_10_stems_and_contexts(tmp_path):
    out_json = tmp_path / "audit.json"
    out_md = tmp_path / "audit.md"
    audit = build_native_speaker_stem_audit(
        lexicon_path=os.path.join(PROJECT_ROOT, "data", "discovered_lexicon.json"),
        staged_dir=os.path.join(PROJECT_ROOT, "data", "threads_staged"),
        output_json_path=str(out_json),
        output_md_path=str(out_md),
    )
    assert audit["total_stems"] == 10
    assert audit["single_post_fast_track_count"] == 7
    assert out_json.is_file()
    assert out_md.is_file()
    md_text = out_md.read_text(encoding="utf-8")
    assert "официант" in md_text
    assert "қонақ" in md_text
    assert EMOJI_RE.search(md_text) is None


def test_build_disjoint_social_batches_has_zero_leakage(tmp_path):
    out_dir = tmp_path / "social_v2"
    summary = build_disjoint_social_batches(
        staged_dir=os.path.join(PROJECT_ROOT, "data", "threads_staged"),
        reviews_csv=os.path.join(PROJECT_ROOT, "data", "raw_corpora_cache", "reviews_2gis.csv"),
        mangi_jsonl=os.path.join(PROJECT_ROOT, "data", "raw_corpora_cache", "mangi_nlp.jsonl"),
        test_csv=os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_test.csv"),
        cross_domain_json=os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_cross_domain.json"),
        output_dir=str(out_dir),
        fetch_live_threads=False,
    )
    assert summary["total_verified_comments"] >= 200
    assert summary["excluded_leakage_matches"] >= 2

    cd = json.load(open(os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_cross_domain.json"), encoding="utf-8"))
    ts = list(csv.DictReader(open(os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_test.csv"), encoding="utf-8")))
    forbidden_sha = {r["sha256"] for r in cd} | {r["sha256"] for r in ts}
    forbidden_norm = {" ".join(r["text"].lower().split()) for r in cd} | {" ".join(r["text"].lower().split()) for r in ts}

    for fn in os.listdir(out_dir):
        if not fn.endswith(".json"):
            continue
        payload = json.load(open(out_dir / fn, encoding="utf-8"))
        for it in payload.get("items", []):
            txt = it["text_anonymized"].strip()
            sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            norm = " ".join(txt.lower().split())
            assert sha not in forbidden_sha
            assert norm not in forbidden_norm
```

- [ ] **Step 2: Run the failing test suite**

Run:
`C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_subproject4_track1.py -v`
Expected: FAIL (`ModuleNotFoundError` / `AssertionError`).

- [ ] **Step 3: Harden `src/auto_fst/guard.py` and `models/fst_sentinel.py`**

1. In `src/auto_fst/guard.py`:
   - Add the standard native/lexicalized roots audited in Sub-Project 1 (`"қайнат"`, `"қайна"`, `"жиіркеніш"`, `"жиіркен"`, `"мазақ"`, `"ниет"`, `"қонақ"`, `"сөйле"`, `"сөйлеу"`, `"қалдыр"`, `"қал"`, `"кешір"`, `"жағым"`, `"әдей"`, `"тас"`) to `RESERVED_NATIVE_ROOTS`.
   - Add `RegressionGuard.is_inflected_native_variant(self, candidate_root: str) -> bool` checking whether stripping verbal-noun `-у`, causative `-т`/`-дыр`/`-дір`/`-тыр`/`-тір` lands in `RESERVED_NATIVE_ROOTS`, and return `False, f"Reserved or inflected native root collision: '{c_clean}'..."` in `validate_candidate`.
2. In `models/fst_sentinel.py`:
   - Add `fast_track_min_posts: int = 2, fast_track_min_occurrences: int = 2` to `passes_morphophonological_promotion` and require `len(posts) >= fast_track_min_posts and int(entry.get("count", len(posts))) >= fast_track_min_occurrences` before `voiceless_coda_assimilation` can promote.
   - Add `fast_track_min_posts: int = 2, fast_track_min_occurrences: int = 2` to `AutoFSTSentinel.__init__` and forward them inside `_try_promote_candidate`.
   - Ensure `process_batch` checks `RegressionGuard.is_inflected_native_variant` / `RESERVED_NATIVE_ROOTS` cleanly.

- [ ] **Step 4: Implement `src/auto_fst/stem_audit.py` and `scripts/expand_social_batches.py`**

1. `src/auto_fst/stem_audit.py`:
   - Read `lexicon_path` (`data/discovered_lexicon.json`), load verified comments from `staged_dir`, pair each root with up to 2 exact observed context snippets, categorize against `RESERVED_NATIVE_ROOTS` + linguistic audit classifications (`genuine_loanword` for `билет`, `официант`; `native_standard_or_inflected` for the other 8), include `reviewer_verdict: "PENDING_NATIVE_REVIEW" | "CONFIRMED_NATIVE" | "CONFIRMED_LOANWORD"` fields, and write JSON + clean Markdown (zero emojis).
2. `scripts/expand_social_batches.py`:
   - Build canonical forbidden sets `forbidden_sha` and `forbidden_norm` from `test_csv` (`kazai_bench_v2_test.csv`) and `cross_domain_json` (`kazai_bench_v2_cross_domain.json`).
   - Collect verified items from `staged_dir` (filtering out any text hitting `forbidden_sha` or `forbidden_norm`), optionally poll public Kazakh Threads queries (`harvest_threads_search` for `"каспи"`, `"кринж"`, `"вайб"`, `"бронь"`, `"жеткізу"` with `timeout_sec=5.0` and silent fallback if blocked/unreachable when `fetch_live_threads=True`), ingest `reviews_2gis.csv` (`label` ignored, raw human review text anonymized via `anonymize_social_text`) and Kazakh-filtered `mangi_nlp.jsonl` items (`detect_comment_language(t)[0] == "kk"`), deduplicate globally by normalized text hash, assign diverse `post_id`s by source record (`rev2gis_{i}`, `mangi_{i}`), write `data/social_staged_v2/batch_*.json` + manifest `batch_summary.json`, and run CLI entrypoint cleanly.

- [ ] **Step 5: Update existing `tests/test_continuous_learning_loop.py` lines 161–238 and verify Task 1 tests pass**

Update `tests/test_continuous_learning_loop.py` lines 161–238 to verify:
- Single-post `"официант"` (`posts={"p1"}`) returns `(False, "")`, and 2-post `"официант"` (`posts={"p1", "p2"}, count=2`) returns `(True, "voiceless_coda_assimilation")`.
- Batch replay test uses genuine novel loanwords/slang (`"официант"`, `"кринж"`, `"вайб"`, `"бронь"`) across `p1..p4`, asserting `"официант"` & `"кринж"` (or `"вайб"`) promote while native `"сөйле"` is NOT promoted.

Run:
`C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_subproject4_track1.py tests/test_fst_sentinel.py tests/test_claims_auditor.py tests/test_api_v1_analyze_and_lexicon.py -v`
Expected: All pass.

- [ ] **Step 6: Commit Task 1**

```bash
git add src/auto_fst/guard.py src/auto_fst/stem_audit.py models/fst_sentinel.py scripts/expand_social_batches.py tests/test_subproject4_track1.py tests/test_continuous_learning_loop.py
git commit -m "feat(track1): raise single-post fast-track threshold, harden native root guard, and add disjoint social builder"
```

---

### Task 2: Active-ONNX Track 1, Phase 4 Cross-Domain & Held-Out McNemar Significance (`KazAI-Bench v2`)

**Files:**
- Modify: `models/continuous_evaluator.py:121-152,192-468`
- Modify: `scripts/run_continuous_learning.py:28-140`
- Modify: `models/domain_calibrator.py:56-70,132-146,242-265`
- Modify: `scripts/evaluate_cross_domain_robustness.py:45-199,311-358`
- Modify: `scripts/evaluate_statistical_significance.py:1-40,180-206`
- Modify: `tests/test_continuous_learning_loop.py:339-470`, `tests/test_evaluate_cross_domain.py:35-116`
- Create: `tests/test_subproject4_phase4_stats.py`

**Interfaces:**
- Produces:
  - `ContinuousLearningEvaluator(..., detector_before=None, detector_after=None, use_onnx: bool = True)` (defaults to `ONNXDualStreamDetector` on `data/kazai_bench_v2_cross_domain.json`, reads `calibrated_threshold` from `model_config.json`, hot-reloads overlay into `morpheme_tokenizer.fst`)
  - `ONNX_STABILITY_THRESHOLDS: Tuple[float, ...] = (0.10, 0.20, 0.25, 0.35, 0.50, 0.65, 0.80, 0.90)` in `models/domain_calibrator.py`
  - `run_cross_domain_evaluation(..., use_onnx: bool = True)` defaulting to `data/kazai_bench_v2_cross_domain.json`, `data/cross_domain_evaluation_v2.json`, and `docs/reports/2026-11-13-phase4-cross-domain-v2-report.md`
  - `evaluate_statistical_significance_v2(test_csv_path, weights_path, vocab_path, config_path, onnx_path, output_json_path, output_report_path) -> Dict[str, Any]` in `scripts/evaluate_statistical_significance.py`

- [ ] **Step 1: Write failing tests for active-ONNX Track 1, Phase 4 v2 evaluation, and real McNemar v2 on `kazai_bench_v2_test.csv`**

Create `tests/test_subproject4_phase4_stats.py`:

```python
# -*- coding: utf-8 -*-
import json
import os
import re
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.continuous_evaluator import ContinuousLearningEvaluator
from models.domain_calibrator import ONNX_STABILITY_THRESHOLDS
from scripts.evaluate_cross_domain_robustness import run_cross_domain_evaluation
from scripts.evaluate_statistical_significance import evaluate_statistical_significance_v2

EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u26ff\u2700-\u27bf\ufe0f]")


def test_phase4_cross_domain_runs_active_onnx_on_kazai_bench_v2(tmp_path):
    out_json = tmp_path / "cd_v2.json"
    out_md = tmp_path / "cd_v2.md"
    res = run_cross_domain_evaluation(
        benchmark_path=os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_cross_domain.json"),
        output_json=str(out_json),
        output_report=str(out_md),
        dry_run=True,
        use_onnx=True,
    )
    assert res["inference_backend"] == "onnx"
    assert abs(res["calibrated_threshold"] - 0.25) < 0.05
    assert res["total_evaluated"] == 10
    assert len(res["per_domain"]) == 5
    assert "unseen_generator_breakdown" in res
    md = out_md.read_text(encoding="utf-8")
    assert EMOJI_RE.search(md) is None


def test_statistical_significance_v2_computes_real_mcnemar_and_bootstrap(tmp_path):
    out_json = tmp_path / "stats_v2.json"
    out_md = tmp_path / "stats_v2.md"
    res = evaluate_statistical_significance_v2(
        test_csv_path=os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_test.csv"),
        weights_path=os.path.join(PROJECT_ROOT, "models", "weights", "dual_stream_best.pt"),
        vocab_path=os.path.join(PROJECT_ROOT, "models", "weights", "vocab.json"),
        config_path=os.path.join(PROJECT_ROOT, "models", "weights", "model_config.json"),
        onnx_path=os.path.join(PROJECT_ROOT, "models", "weights", "model_quantized.onnx"),
        output_json_path=str(out_json),
        output_report_path=str(out_md),
        n_bootstraps=100,
    )
    assert res["n_test"] == 400
    assert "mcnemar_overall" in res
    assert "contingency_matrix" in res["mcnemar_overall"]
    cm = res["mcnemar_overall"]["contingency_matrix"]
    assert sum(sum(r) for r in cm) == 400
    assert "onnx_int8_metrics" in res
    assert 0.80 <= res["onnx_int8_metrics"]["roc_auc"] <= 0.995
    assert out_md.is_file()
```

- [ ] **Step 2: Run the failing test**

Run:
`C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_subproject4_phase4_stats.py -v`
Expected: FAIL.

- [ ] **Step 3: Upgrade `models/continuous_evaluator.py` and `scripts/run_continuous_learning.py` to active `ONNXDualStreamDetector` + `kazai_bench_v2_cross_domain.json`**

1. In `models/continuous_evaluator.py`:
   - Add `use_onnx: bool = True` to `ContinuousLearningEvaluator.__init__` and resolve `calibrated_threshold` automatically from `models/weights/model_config.json` (`0.2500`) when `use_onnx=True` and threshold wasn't explicitly overridden (`calibrated_threshold is None`).
   - Build a helper `_make_detector(overlay: DynamicFSTOverlay)`: when `use_onnx=True`, instantiate `ONNXDualStreamDetector()` (`calibrated_threshold=self.calibrated_threshold`), verify `is_onnx_active is True`, attach `overlay` to `det.morpheme_tokenizer.fst`, `det.fallback_detector.fst`, and `det.profiler.fst` (so newly promoted stems genuinely alter `morph_ids` and `gate_value`!). Use `det.predict_document(txt)` for both probability AND mean chunk `gate_value` in `evaluate_social_comments`, and score `eval_records` in `_score_benchmark_records` in batches while asserting `det._last_inference_backend == "onnx"`.
   - When `use_onnx=False`, preserve `OfflineHeuristicDetector` fallback path for pure unit tests.
2. In `scripts/run_continuous_learning.py`:
   - Update CLI defaults to v2 paths (`staged_dir="data/social_staged_v2"`, `benchmark_path="data/kazai_bench_v2_cross_domain.json"`, `lexicon_path="data/discovered_lexicon_v2.json"`, `buffer_path="data/sentinel_buffer_v2.json"`, `audit_path="data/sentinel_audit_v2.json"`, `eval_output="data/continuous_learning_eval_v2.json"`, `report_output="docs/reports/2026-11-13-track1-continuous-learning-v2-report.md"`) and forward `fast_track_min_posts=2`, `fast_track_min_occurrences=2`, and `use_onnx=True`.

- [ ] **Step 4: Upgrade `models/domain_calibrator.py`, `scripts/evaluate_cross_domain_robustness.py`, and `scripts/evaluate_statistical_significance.py`**

1. In `models/domain_calibrator.py`:
   - Add `ONNX_STABILITY_THRESHOLDS = (0.10, 0.20, 0.25, 0.35, 0.50, 0.65, 0.80, 0.90)`.
   - In `DomainCalibrator.__init__`: keep explicit `default_threshold` override (default `0.2500` when used with ONNX, `0.9980` preserved if caller passes `0.9980`).
2. In `scripts/evaluate_cross_domain_robustness.py`:
   - Update defaults to `benchmark_path="data/kazai_bench_v2_cross_domain.json"`, `output_json="data/cross_domain_evaluation_v2.json"`, `output_report="docs/reports/2026-11-13-phase4-cross-domain-v2-report.md"`.
   - Add `use_onnx: bool = True`. Instantiate `ONNXDualStreamDetector()`, use its `calibrated_threshold` (`0.2500`) and `ONNX_STABILITY_THRESHOLDS`, record `"inference_backend": active_detector._last_inference_backend` (`"onnx"` when active) and `"unseen_generator_breakdown"` summarizing actual KazAI-Bench v2 generator families (`Adaption-LLM-Kazakh`, `Alpaca-Kazakh-LLM`, `Qwen-2.5-7B-Instruct`) honestly (detection rate, open-set OOD flag rate, and predicted profiler family counts).
3. In `scripts/evaluate_statistical_significance.py`:
   - Keep `compute_mcnemar_test`, `compute_bootstrap_ci`, and legacy `run_statistical_evaluation` intact, adding `--v2` CLI mode and `evaluate_statistical_significance_v2(...)`:
     - Loads `data/kazai_bench_v2_test.csv` ($N=400$), loads `models/weights/dual_stream_best.pt` + `DeterministicKazakhTokenizer` (`vocab.json`) + `MorphemeTokenizer`, computes probabilities for:
       - `semantic_only` (`gate = 1.0`, matching Sub-Project 3's semantic ablation stream)
       - `dual_stream_pt` (adaptive dynamic gate)
       - `onnx_int8` (`ONNXDualStreamDetector().predict_document`)
     - Evaluates McNemar's test (both overall and short-text subset `len(text) <= 80` or `< 15` words — adapt cleanly to text length distribution in `kazai_bench_v2_test.csv` by reporting median-word split too!) + 1,000-bootstrap 95% CIs on ROC-AUC, F1, Accuracy, and Human FP Rate.

- [ ] **Step 5: Update `tests/test_continuous_learning_loop.py` and `tests/test_evaluate_cross_domain.py`, and verify Task 2 tests pass**

Update `tests/test_continuous_learning_loop.py` (`TestTask4` & `TestTask5`) and `tests/test_evaluate_cross_domain.py` so they test the active ONNX detector & realistic non-circular bounds (`ROC-AUC in [0.75, 0.995]`, `inference_backend == "onnx"`, `zero_regression_verified` cleanly checked).
Run:
`C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_subproject4_phase4_stats.py tests/test_continuous_learning_loop.py tests/test_evaluate_cross_domain.py tests/test_subproject4_track1.py -v`
Expected: All pass.

- [ ] **Step 6: Commit Task 2**

```bash
git add models/continuous_evaluator.py scripts/run_continuous_learning.py models/domain_calibrator.py scripts/evaluate_cross_domain_robustness.py scripts/evaluate_statistical_significance.py tests/test_subproject4_phase4_stats.py tests/test_continuous_learning_loop.py tests/test_evaluate_cross_domain.py
git commit -m "feat(eval): switch Track 1, Phase 4, and McNemar significance to active Dual-Stream ONNX on KazAI-Bench v2"
```

---

### Task 3: Chapter 5 Kazakh-FEVER Checkpoint Evaluation & 16-D Morphological Ablation (`N = 141`)

**Files:**
- Create: `scripts/evaluate_fever_checkpoint.py`
- Create: `tests/test_subproject4_fever_eval.py`

**Interfaces:**
- Consumes: `models.morpho_nli_verifier.{MorphoNLIVerifier, MorphologicalAffixExtractor}`, `scripts.train_nli_verifier.{prepare_nli_pairs, normalize_label}`, `scripts.run_verification_benchmark.compute_fever_score`
- Produces:
  - `evaluate_fever_checkpoint(checkpoint_path, test_path, corpus_path, backbone_name="kz-transformers/kaz-roberta-conversational", output_json_path=..., output_report_path=..., batch_size=16, model_override=None, tokenizer_override=None) -> Dict[str, Any]`
  - Cached-`h_cls` exact 6-mode ablation evaluator (`Ours (Full Morpho Cross-Encoder)`, `- Negation Alignment`, `- Temporal / Calendar Conflicts`, `- Evidentials & Epistemic Modals`, `- FST Root Analysis`, `Surface Token Overlap Only`, plus `Text-Only (Zero Morpho Features)`).

- [ ] **Step 1: Install `transformers` (+ `huggingface_hub`, `safetensors`) in Python 3.12 if missing**

Run:
`C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pip install -q transformers huggingface_hub safetensors`

- [ ] **Step 2: Write failing unit tests for `scripts/evaluate_fever_checkpoint.py`**

Create `tests/test_subproject4_fever_eval.py` with a deterministic dummy encoder & `MorphoNLIVerifier` state dict verifying:
1. State-dict loading into `MorphoNLIVerifier` validates exact keys (`encoder.*`, `classifier.weight`, `classifier.bias`).
2. Caching `h_cls` once and running `classifier(torch.cat([h_cls, masked_morph], dim=-1))` produces predictions numerically identical (`max_abs_diff < 1e-6`) to full `model.forward(input_ids, attention_mask, morpho_features)`.
3. All ablation modes + `compute_fever_score` metrics (`accuracy`, `macro_f1`, `fever_score`, `hard_nei_f1`) compute accurately and emit zero-emoji JSON & Markdown report.

- [ ] **Step 3: Run failing test**

Run:
`C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_subproject4_fever_eval.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 4: Implement `scripts/evaluate_fever_checkpoint.py`**

Key requirements:
- Reuse `_load_jsonl`, `prepare_nli_pairs`, and `normalize_label` from `scripts/train_nli_verifier.py`.
- Load checkpoint `state_dict` on CPU, instantiate `MorphoNLIVerifier(backbone_name_or_path=backbone_name, hidden_dim=768, morpho_dim=16, num_classes=3, dropout_prob=0.0)`, strip unexpected keys only if `strict=True` reports `position_ids` buffer, validate strict weight alignment (`load_state_dict(..., strict=True)`).
- Encode `(claim, evidence)` pairs with `AutoTokenizer.from_pretrained(backbone_name)` (`max_length=256`, `padding=True`, `truncation=True`), extract unmasked `16-D` `MorphologicalAffixExtractor` vectors for all pairs, run `encoder` ONCE in mini-batches under `torch.no_grad()` to collect `h_cls` (`[N, 768]`), then apply each ablation mask (`mask_indices`) cleanly to a clone of `morpho_features` and pass through `model.classifier`.
- Compute Accuracy (%), Macro-F1 (%), Strict FEVER Score (%), and Hard `NOT_ENOUGH_INFO` F1 (%) + per-class confusion counts (`SUPPORTED=0`, `REFUTES=1`, `NOT_ENOUGH_INFO=2`).
- Write `data/fever_checkpoint_eval_v2.json` & `docs/reports/2026-11-13-fever-checkpoint-eval-v2-report.md` (zero emojis).

- [ ] **Step 5: Verify unit tests pass and commit Task 3**

Run:
`C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_subproject4_fever_eval.py -v`
Commit:
```bash
git add scripts/evaluate_fever_checkpoint.py tests/test_subproject4_fever_eval.py
git commit -m "feat(fever): add verified PyTorch checkpoint and 16-D morphological ablation evaluator for Kazakh-FEVER test set"
```

---

### Task 4: Execute Kaggle Dual-T4 5-Stage `KazRoBERTa` Kernel + All Local Sweeps + Pre-Thesis Summary Report

**Files:**
- Create / Update outputs:
  - `data/native_speaker_stem_audit.json` & `docs/reports/2026-11-13-native-speaker-stem-audit.md`
  - `data/social_staged_v2/batch_*.json`
  - `data/discovered_lexicon_v2.json`, `data/sentinel_buffer_v2.json`, `data/sentinel_audit_v2.json`
  - `data/continuous_learning_eval_v2.json` & `docs/reports/2026-11-13-track1-continuous-learning-v2-report.md`
  - `data/cross_domain_evaluation_v2.json` & `docs/reports/2026-11-13-phase4-cross-domain-v2-report.md`
  - `data/statistical_evaluation_v2.json` & `docs/reports/2026-11-13-statistical-evaluation-v2-report.md`
  - `data/fever_checkpoint_eval_v2.json` & `docs/reports/2026-11-13-fever-checkpoint-eval-v2-report.md`
  - `data/kaggle_dual_stream_v2/*` & `docs/reports/2026-11-13-kaggle-5stage-ablation-report.md`
  - `docs/reports/2026-11-13-subproject4-pre-thesis-sweep-report.md`

- [ ] **Step 1: Push Kaggle Dual-T4 `KazRoBERTa` 5-stage ablation kernel cleanly**

Run:
`C:\Users\Roza\AppData\Local\Programs\Python\Python312\Scripts\kaggle.exe kernels push -p kaggle_runner/kernels/dual_stream_trainer`
Confirm queued/running via `kaggle kernels status dauletanekesh/kazakh-gpu-runner-nb` (using asynchronous wait/schedule rather than tight shell sleeps).

- [ ] **Step 2: Run all local verified sweeps in full**

Run sequentially:
1. Native-speaker audit + Disjoint social expansion:
   - `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m src.auto_fst.stem_audit`
   - `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe scripts/expand_social_batches.py --fetch-live-threads`
2. Track 1 v2 active-ONNX continuous learning sweep:
   - `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe scripts/run_continuous_learning.py`
3. Phase 4 v2 cross-domain robustness & McNemar v2 significance:
   - `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe scripts/evaluate_cross_domain_robustness.py`
   - `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe scripts/evaluate_statistical_significance.py --v2`
4. Chapter 5 FEVER `output/best_ours_morpho_verifier.pt` evaluation (`N=141`):
   - `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe scripts/evaluate_fever_checkpoint.py`

- [ ] **Step 3: Collect Kaggle Dual-T4 output and evaluate optional teacher distillation**

Once `kaggle kernels status dauletanekesh/kazakh-gpu-runner-nb` reports `complete`:
- Download outputs: `kaggle kernels output dauletanekesh/kazakh-gpu-runner-nb -p data/kaggle_dual_stream_v2`
- Inspect `kazai_bench_v2_5stage_ablation.json` & `teacher_logits_v2.json`.
- If `teacher_logits_v2.json` contains clean train-only teacher logits (`len == 1600` matching `kazai_bench_v2_train.csv`), evaluate teacher-distilled CPU training (`scripts/train_and_export_dual_stream_onnx.py --teacher-logits data/kaggle_dual_stream_v2/teacher_logits_v2.json`) and retain if it improves validation/test metrics; then re-run Track 1 v2 / Phase 4 v2 / McNemar v2 if weights updated.
- Write `docs/reports/2026-11-13-kaggle-5stage-ablation-report.md` summarizing all 5 GPU stages + McNemar comparisons.

- [ ] **Step 4: Run complete pytest verification and invariance checks**

Run:
`C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_subproject4_track1.py tests/test_subproject4_phase4_stats.py tests/test_subproject4_fever_eval.py tests/test_fst_sentinel.py tests/test_continuous_learning_loop.py tests/test_evaluate_cross_domain.py tests/test_dual_stream_onnx_pipeline.py tests/test_kazai_bench_v2.py tests/test_claims_auditor.py tests/test_api_v1_analyze_and_lexicon.py -v`
Verify:
- `git diff --stat main..HEAD -- thesis/chapters/ aist2026/` is empty.
- Zero decorative emojis across all created/edited files.
- Write master consolidated metrics report `docs/reports/2026-11-13-subproject4-pre-thesis-sweep-report.md` and commit all outputs (`git add -f docs/reports/*.md`).
