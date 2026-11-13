# Design Spec: Calibrated OOD Generator Detection & Empirical Attribution (`MultiModelGeneratorProfiler`, Improvement 2)

**Date:** 2026-11-14
**Status:** Drafted for User Review
**Scope:** Option A Improvement 2 — Calibrating `MultiModelGeneratorProfiler` (`models/generator_profiler.py` & `hf_space/models/generator_profiler.py`), reproducible offline train-only calibration (`scripts/calibrate_generator_profiler.py`), Phase 4 cross-domain & empirical LOGO evaluation (`scripts/evaluate_cross_domain_robustness.py`), and regression/unit tests (`thesis/chapters/` and `aist2026/` remain untouched until Sub-Project 5).

---

## 1. Problem Diagnosis & Empirical Baseline

Examination of `data/cross_domain_evaluation_v2.json` (`N = 500`), `models/generator_profiler.py`, and training-only distributions in `data/kazai_bench_v2_train.csv` (`N = 1,600`: `human=800`, `Alpaca-Kazakh-LLM=609`, `Qwen-2.5-7B-Instruct=161`, `Adaption-LLM-Kazakh=30`) established two structural causes behind the current `0.00%` OOD recall and `N/A` attribution accuracy:

1. **Taxonomy & Marker Mismatch (`KNOWN_GENERATOR_FAMILIES` vs Real KazAI-Bench v2 Generators):**
   - `MultiModelGeneratorProfiler` was authored strictly around 5 synthetic Phase 2 templates (`ISSAI-KazLLM-70B`, `Sherkala-8B`, `DeepSeek-R1`, `GPT-4o`, `Qwen-2.5-72B`), using 4 lexicon/calque indicator dimensions (`logical_reasoning_density`, `diplomatic_macro_density`, `infrastructural_domain_density`, `calque_translationese_rate`) whose means lie in `[0.0000, 0.0191]` across all `1,600` rows of `data/kazai_bench_v2_train.csv`.
   - In `data/kazai_bench_v2_train.csv` and `data/kazai_bench_v2_cross_domain.json`, zero samples belong to those 5 synthetic families; all AI documents originate from open-weights Kazakh instruction/adapted models (`Alpaca-Kazakh-LLM`, `Qwen-2.5-7B-Instruct`, `Adaption-LLM-Kazakh`).
2. **Uncalibrated `GPT-4o` Attractor + Loose Scalar Threshold (`ood_threshold = 2.15`):**
   - On the 5 Phase 2 centroids, synthetic known-family documents lie within `[0.227, 1.092]` of their true centroids, whereas the fixed global threshold `ood_threshold = 2.15` is roughly `2x–5x` wider than intra-family spread.
   - Because `GPT-4o`'s centroid sits near zero on all 4 signature dimensions (`0.02, 0.01, 0.02, 0.00`), natural Kazakh prose (`abstract_deriv ~ 0.06`, `affix_depth ~ 0.73`, `uniformity ~ 0.66–0.79`) lands at distance `0.74–1.16` from `GPT-4o` — well inside `2.15`. Consequently, `741/800` (`92.6%`) training AI rows and `190/250` cross-domain AI rows are absorbed into `GPT-4o` (`0.0%` OOD on `Adaption-LLM-Kazakh` and `Qwen-2.5-7B-Instruct`, `0.3%` on `Alpaca-Kazakh-LLM`).
   - Additionally, Phase 2 Stage-2 profiling stops early with `"Authentic Human"` whenever Stage-1 ONNX assigns `ai_probability < calibrated_threshold` (`0.25`), bounding end-to-end Stage-2 OOD sensitivity to documents flagged AI by Stage-1 (~`79.6%` on baseline `cross_domain_evaluation_v2.json`; Stage-1 improvements belong to Improvement 3).

---

## 2. Leakage-Free Calibration Discipline

All empirical parameters, class statistics, covariance matrices, and OOD thresholds MUST strictly uphold split isolation:
1. **Allowed sources for `phase2_archetypes` calibration:** Only `REFERENCE_CENTROIDS` and the deterministic synthetic Phase 2 template corpus (`scripts/evaluate_multi_generator_profiler.build_multi_generator_eval_corpus(docs_per_family=12, random_seed=42)`). Negative-control threshold validation may reference `data/kazai_bench_v2_train.csv` ONLY.
2. **Allowed source for `kazai_v2_empirical` calibration:** Strictly `data/kazai_bench_v2_train.csv` (`N = 800` AI rows across `Alpaca-Kazakh-LLM`, `Qwen-2.5-7B-Instruct`, `Adaption-LLM-Kazakh`, and `N = 800` `human` controls for verification).
3. **Prohibited reads during calibration:** `scripts/calibrate_generator_profiler.py` MUST NOT read, reference, or optimize over `data/kazai_bench_v2_test.csv` or `data/kazai_bench_v2_cross_domain.json`, enforced via explicit path assertions in the script and unit tests.
4. **Feature domain-neutrality:** Features in both modes use morphosyntactic, syntactic, FST suffix-depth, and punctuation/length distributions only — never genre topic keywords or dataset-specific lexical memorization.

---

## 3. Architecture: Dual-Mode Pure-Python `MultiModelGeneratorProfiler`

`models/generator_profiler.py` (kept byte-identical with `hf_space/models/generator_profiler.py`) implements a unified `MultiModelGeneratorProfiler` supporting two explicit profiling modes parameterized via a structured mode registry (`_PROFILE_MODE_CONFIGS`), avoiding code duplication and maintaining zero NumPy/PyTorch runtime dependencies.

### 3.1 Public API & Backward Compatibility

```python
DEFAULT_OOD_THRESHOLDS: Dict[str, float] = {
    "phase2_archetypes": 1.40,
    "kazai_v2_empirical": 1.08,
}

class MultiModelGeneratorProfiler:
    def __init__(
        self,
        fst_overlay: Optional[Any] = None,
        ood_threshold: Optional[float] = None,
        active_families: Optional[Sequence[str]] = None,
        profile_mode: str = "phase2_archetypes",
    ) -> None: ...
```

- Calling `MultiModelGeneratorProfiler()` with no arguments initializes `profile_mode="phase2_archetypes"` and `ood_threshold=1.40`, preserving compatibility with `ONNXDualStreamDetector`, `OfflineHeuristicDetector`, `hf_space/app.py`, `api/main.py`, and all existing Phase 2/3/4 unit tests.
- Passing `ood_threshold=<float>` overrides the mode's default threshold cleanly. Passing an unknown `profile_mode` raises `ValueError`.
- `GeneratorProfileResult` retains all existing fields (`predicted_family`, `archetype_label`, `is_unseen_generator`, `confidence`, `ood_distance`, `ood_threshold`, `family_probabilities`, `feature_vector`, `dominant_traits`) and adds `profile_mode: str = "phase2_archetypes"` with serialization in `to_dict()`.
- `profile_document(text, ai_probability=1.0, verdict="Machine-Generated", human_threshold=None)` preserves the exact Stage-1 human short-circuit (`eff_threshold = 0.40 if human_threshold is None else float(human_threshold)`).
- `GENERATOR_ARCHETYPE_LABELS` adds entries for:
  - `"Alpaca-Kazakh-LLM": "Kazakh Instruction-Tuned Alpaca LLM"`
  - `"Qwen-2.5-7B-Instruct": "Compact Open-Weights Multilingual LLM"`
  - `"Adaption-LLM-Kazakh": "Kazakh-Adapted Llama LLM"`

### 3.2 Mode A: `profile_mode="phase2_archetypes"` (Calibrated 8-D Per-Family Distance)

- **Families & Features:** `KNOWN_GENERATOR_FAMILIES` (`5` archetypes) and `8-D` `FEATURE_NAMES`.
- **Calibrated Parameters:** `PHASE2_CALIBRATED_CENTROIDS` and per-family standard deviations `PHASE2_FAMILY_SCALES` (floored by `[0.05, 0.03, 0.03, 0.03, 0.03, 0.025, 0.08, 0.045]` so sparse marker coordinates never divide by near-zero variance).
- **Distance Geometry:** For family `f` and `8-D` vector `x`:
  ```
  diff_i = (x_i - mu_{f,i}) / sigma_{f,i}
  d(x, f) = max(sqrt(mean_i(diff_i^2)), 0.82 * unexplained_max(x, f))
  ```
  where `unexplained_max` preserves the existing signature-feature asymmetry check for `SIGNATURE_FEATURES` (`x_i >= 0.12` while `mu_{f,i} <= 0.05`) and `calque_translationese_rate >= 0.20`.
- **Softmax Attribution Probabilities:** Uses inverse-distance temperature `scale = 3.0` (`exp(-3.0 * (d - min_d))`), yielding strong confidence (`> 0.30`) on all known prototypes and clean probability normalization.
- **Calibrated Boundary (`ood_threshold = 1.40`):** Derived from the synthetic known-family envelope (`max min_d = 1.321` across all 60 synthetic documents, `<= 1.053` across Phase 2 unit-test samples, `5.316` on held-out `DeepSeek-R1` LOGO). On negative-control checks using `data/kazai_bench_v2_train.csv` only, `tau = 1.40` yields `93.3%` OOD flagging on `Adaption-LLM-Kazakh`, `90.1%` on `Qwen-2.5-7B-Instruct`, and `74.1%` on `Alpaca-Kazakh-LLM` (compared to `0.0%–0.3%` at `2.15`).
- **OOD Trigger:** `is_unseen = bool(min_dist > self.ood_threshold or features["calque_translationese_rate"] >= 0.30)`.

### 3.3 Mode B: `profile_mode="kazai_v2_empirical"` (25-D Shrinkage Mahalanobis Profiler)

- **Families:** `EMPIRICAL_GENERATOR_FAMILIES = ("Alpaca-Kazakh-LLM", "Qwen-2.5-7B-Instruct", "Adaption-LLM-Kazakh")`.
- **Unified 25-D Feature Space (`EMPIRICAL_FEATURE_NAMES`):**
  1. `8-D` morphosyntactic vector from `extract_morphosyntactic_profile(text)` (`FEATURE_NAMES`).
  2. `9-D` syntactic/agglutinative metrics from `GeneratorPatternProber(fst_overlay=self.fst).probe(text)` (`PROBE_METRIC_NAMES` from `models/pattern_prober.py`, already part of `hf_space/models/`).
  3. `8-D` pure-Python distributional FST & structural features extracted once via `self.fst.analyze_and_segment(norm_text)`:
     - `mean_word_length`
     - `std_word_length`
     - `comma_rate_per_100_chars`
     - `kazakh_cyrillic_ratio`
     - `fst_zero_suffix_ratio`
     - `fst_one_suffix_ratio`
     - `fst_multi_suffix_ratio`
     - `mean_sentence_length_words`
- **Pre-Computed Train Summary Statistics & Exact Subset Pooling:**
  - `scripts/calibrate_generator_profiler.py` stores deterministic unstandardized class summary statistics per family `g` fitted strictly on `data/kazai_bench_v2_train.csv` (`N = 800` AI rows): sample count `n_g`, raw `25-D` mean vector `mu_g`, and raw sample covariance matrix `Cov_g` (`25x25`, unbiased `ddof=1`).
  - At `MultiModelGeneratorProfiler(..., profile_mode="kazai_v2_empirical")` initialization (`__init__`), for any active family subset `F = active_families` (e.g., all 3 families or any 2-family LOGO subset), `__init__` reconstructs the subset standardization vector and pooled within-class precision matrix exactly with zero NumPy dependencies:
    1. Combine class counts, means, and covariances via the exact parallel-group variance identity to obtain subset total mean `mu_F` and subset per-feature standard deviation `s_F[i] = max(1e-4, sqrt(S_F[i][i] / (n_F - 1)))`, where `n_F = sum_{g in F} n_g` and `S_F = sum_{g in F} ((n_g - 1) * Cov_g + n_g * outer(mu_g - mu_F, mu_g - mu_F))`.
    2. Compute standardized pooled within-class covariance across `F`:
       `Sigma_pool[i][j] = (sum_{g in F} (n_g - 1) * Cov_g[i][j] / (n_F - |F|)) / (s_F[i] * s_F[j])`.
    3. Apply regularized shrinkage:
       `Sigma_reg = 0.80 * Sigma_pool + 0.20 * diag(Sigma_pool) + 1e-3 * I_25`.
    4. Invert `Sigma_reg` via pure-Python Gauss-Jordan elimination with partial pivoting (`_invert_matrix_pure_python`, `25x25` -> ~15k operations, `< 1 ms` once per profiler instantiation), yielding exact precision matrix `P = Sigma_reg^{-1}` for both full 3-family closed-set scoring and arbitrary 2-family LOGO subsets.
- **Distance & Attribution Scoring:**
  - For document feature vector `x` and candidate family `c in active_families`:
    `z_c = (x - mu_c) / s_active`
    `d_M(x, c) = sqrt(max(0.0, (z_c^T P z_c) / 25.0))`
  - Predicted closed-set nearest family: `argmin_c d_M(x, c)` with softmax probabilities (`scale = 4.0`).
  - Empirical OOD flag: `min_dist > self.ood_threshold`, with calibrated default `ood_threshold = 1.08` corresponding to the ~85th percentile of in-distribution training Mahalanobis distances (`p50 = 0.7313`, `p85 = 1.0684`, `p90 = 1.2290`), yielding `46.3%` (`Alpaca`), `44.7%` (`Qwen-2.5-7B-Instruct`), and `26.7%` (`Adaption`) 3-fold LOGO unseen recall on real non-calque LLMs and `81.5%` 5-fold CV attribution accuracy (`73.1%` within-`news`).
- **Diagnostics:** `extract_empirical_profile(text)` returns the full 25-D dictionary, populated into `GeneratorProfileResult.feature_vector` when `profile_mode="kazai_v2_empirical"`, while `_describe_dominant_traits` surfaces genuine high-signal structural/morphological descriptors (e.g., chain-length entropy, affix-depth mix, sentence length/uniformity, comma density) rather than dormant synthetic lexicon triggers.

---

## 4. Offline Calibration Utility & Evaluation Pipeline

### 4.1 `scripts/calibrate_generator_profiler.py`
- Supports `--write-json` (`data/generator_profiler_calibration_v2.json`), `--print-python` (formatted tuples ready for `models/generator_profiler.py`), and `--check` (exits non-zero if committed constants in `models/generator_profiler.py` drift beyond `1e-4` from train-derived statistics).
- Runs 5-fold stratified CV and 3-fold LOGO evaluation strictly on `data/kazai_bench_v2_train.csv`, persisting metrics inside `data/generator_profiler_calibration_v2.json`.
- Contains explicit path/filename guard rejecting any path containing `test` or `cross_domain`.

### 4.2 `scripts/evaluate_cross_domain_robustness.py`
- Preserves all existing Phase 4 fields, domain loop, Stage-1 ONNX detector calls (`phase2_archetypes`), and `tests/test_evaluate_cross_domain.py` assertions.
- Adds `evaluate_empirical_profiler_suite(records, stage1_scores, threshold)`:
  - **Closed-set 3-generator attribution (`kazai_v2_empirical`, all 3 active families):** Computes `closed_set_accuracy_ai_all` (`profile_document(text, ai_probability=1.0, verdict="Machine-Generated")` across all `label == 1` records to measure pure Stage-2 attribution capacity) AND `closed_set_accuracy_stage1_flagged` (`profile_document(text, ai_probability=score, verdict=doc_res.verdict, human_threshold=threshold)` across documents flagged AI by Stage-1 ONNX at `score >= threshold`), alongside per-generator confusion counts and balanced recall.
  - **3-fold LOGO unseen OOD detection (`kazai_v2_empirical` with 1 family held out at a time):** Reports per-held-out-generator unseen OOD recall (`tau = 1.08`), mean unseen LOGO recall, and ID seen-family retention rate both unconditionally on held-out AI records (`logo_unseen_ood_recall_raw`) and gated by Stage-1 ONNX predictions (`logo_unseen_ood_recall_stage1_gated`).
- Attaches this as `"empirical_attribution_benchmark"` in the JSON output and renders a clean no-emoji Markdown Section 6 ("Empirical KazAI-Bench v2 Attribution & LOGO Unseen Detection") in `docs/reports/2026-11-13-phase4-cross-domain-v2-report.md`.
- Note on `--dry-run`: when `len(eval_records) == 10` (`dry_run=True`), `empirical_attribution_benchmark` still executes cleanly without zero-division errors, handling genres/generators present in the mini subset gracefully.

---

## 5. Verification Plan

1. **Unit & Calibration Integrity Tests (`tests/test_generator_profiler.py`):**
   - Existing 5 Phase 2 unit tests continue passing in default `phase2_archetypes` mode.
   - Add tests verifying: invalid `profile_mode` raises `ValueError`; `phase2_archetypes` flags representative real non-calque Kazakh LLM prose as OOD (`min_dist > 1.40`) rather than collapsing into `GPT-4o`; `kazai_v2_empirical` extracts all 25 dimensions, attributes representative train-derived profiles correctly, dynamically recomputes valid LOGO precision matrices under 2-family `active_families` subsets (`_invert_matrix_pure_python` verified against known analytical/diagonal cases), and maintains `sum(family_probabilities) == 1.0`.
2. **Calibration Leakage & Drift Test (`tests/test_calibrate_generator_profiler.py`):**
   - Asserts `calibrate_generator_profiler.py` rejects `kazai_bench_v2_test.csv` and `kazai_bench_v2_cross_domain.json`, and confirms zero drift between `data/kazai_bench_v2_train.csv` recomputation and `models/generator_profiler.py` constants.
3. **Phase 2 & Phase 4 Evaluation Suites (`tests/test_evaluate_multi_generator_profiler.py`, `tests/test_evaluate_cross_domain.py`, `tests/test_subproject4_phase4_stats.py`):**
   - Verify `unseen_ood_recall` on Phase 4 benchmark is now substantially above `0.00%` (strictly `> 0.50` across unseen AI samples), `empirical_attribution_benchmark` populates closed-set accuracy and 3-fold LOGO OOD recall cleanly in both `--dry-run` and full `500`-record runs, and reports contain zero decorative emojis.
4. **Bundle Parity & Full Regression (`tests/test_hf_space_bundle.py`, UI, API, Detector tests):**
   - `models/generator_profiler.py` and `hf_space/models/generator_profiler.py` are verified byte-identical.
   - Re-run `scripts/evaluate_multi_generator_profiler.py` and `scripts/evaluate_cross_domain_robustness.py` to regenerate updated metrics JSONs and Markdown reports cleanly.
