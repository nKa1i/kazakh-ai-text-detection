# Calibrated OOD Generator Detection & Empirical Attribution Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Calibrate `MultiModelGeneratorProfiler` into a zero-leakage, zero-NumPy-runtime dual-mode open-set profiler (`phase2_archetypes` with tight per-family variance scaling + `tau_ood = 1.40`, and `kazai_v2_empirical` with 25-D Shrinkage Mahalanobis scoring + `tau_ood = 1.08` fitted strictly on `data/kazai_bench_v2_train.csv`), synchronize byte parity in `hf_space/`, and extend Phase 4 evaluation with closed-set 3-generator attribution and 3-fold LOGO unseen OOD telemetry.

**Architecture:** `models/generator_profiler.py` hosts the pure-Python `25-D` extractor (`8-D` morphosyntactic + `9-D` `GeneratorPatternProber` + `8-D` FST/structural metrics), per-family calibrated Phase 2 geometry (`PHASE2_CALIBRATED_CENTROIDS`, `PHASE2_FAMILY_SCALES`), Gauss-Jordan linear algebra (`_invert_matrix_pure_python`, `_compute_pooled_subset_moments`), and mode dispatch across `phase2_archetypes` and `kazai_v2_empirical`. `scripts/calibrate_generator_profiler.py` reproducibly computes empirical summary statistics strictly from `data/kazai_bench_v2_train.csv` (enforcing path rejection on `test`/`cross_domain`), writes delimited `EMPIRICAL_CLASS_STATS` into both `models/generator_profiler.py` and `hf_space/models/generator_profiler.py`, and verifies zero parameter drift via `--check`. `scripts/evaluate_cross_domain_robustness.py` preserves existing Phase 4 metrics under `phase2_archetypes` while reporting `empirical_attribution_benchmark` (closed-set accuracy + 3-fold LOGO unseen OOD recall) under `kazai_v2_empirical`.

**Tech Stack:** Python 3.12 (`C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe`), `pytest` / `unittest`, pure Python stdlib runtime in `models/generator_profiler.py`, NumPy only in offline scripts (`scripts/calibrate_generator_profiler.py`).

**Spec Reference:** `docs/superpowers/specs/2026-11-14-ood-generator-calibration-design.md`

## Global Constraints

- Zero edits to `thesis/chapters/` or `aist2026/` (deferred to Sub-Project 5).
- Maintain exact byte-for-byte parity between `models/generator_profiler.py` and `hf_space/models/generator_profiler.py`.
- Zero NumPy or PyTorch imports inside `models/generator_profiler.py` (HF Space compatibility).
- Zero leakage: `scripts/calibrate_generator_profiler.py` and all parameter estimation must NEVER read or optimize over `data/kazai_bench_v2_test.csv` or `data/kazai_bench_v2_cross_domain.json`.
- Zero decorative emojis in any modified/generated Python code, JSON output, or Markdown reports.
- Work in an isolated feature branch created via `superpowers:using-git-worktrees` (or isolated git worktree/branch before Task 1 execution).

---

## File Map

| File | Responsibility |
| :--- | :--- |
| `models/generator_profiler.py` | Dual-mode `MultiModelGeneratorProfiler`, `25-D` extraction, Phase 2 per-family scales (`tau=1.40`), pure-Python Gauss-Jordan & pooled subset shrinkage Mahalanobis (`tau=1.08`), delimited `EMPIRICAL_CLASS_STATS` block |
| `hf_space/models/generator_profiler.py` | Byte-identical mirror of `models/generator_profiler.py` |
| `scripts/calibrate_generator_profiler.py` | Train-only offline calibrator with leakage path guard, 5-fold CV & 3-fold LOGO audit, `--write` JSON + profiler constants updater, and `--check` drift detector |
| `data/generator_profiler_calibration_v2.json` | Audited train-only calibration artifact (`N=800` AI rows from `kazai_bench_v2_train.csv` + Phase 2 synthetic corpus) |
| `scripts/evaluate_cross_domain_robustness.py` | Add `evaluate_empirical_profiler_suite`, attach `empirical_attribution_benchmark`, render no-emoji Section 6 Markdown report |
| `tests/test_generator_profiler.py` | Test calibrated `phase2_archetypes` non-calque OOD rejection, `25-D` extraction, `_invert_matrix_pure_python`, `kazai_v2_empirical` attribution, 2-family LOGO dynamic inversion, and invalid `profile_mode` |
| `tests/test_calibrate_generator_profiler.py` | Test leakage path guard rejection (`test.csv` / `cross_domain.json`) and `--check` zero-drift consistency |
| `tests/test_evaluate_cross_domain.py` | Assert `unseen_ood_recall > 0.50` on full `500`-record benchmark and verify `empirical_attribution_benchmark` schema in dry-run and full runs |
| `tests/test_subproject4_phase4_stats.py` | Verify updated Phase 4 `unseen_ood_recall` and `empirical_attribution_benchmark` invariants cleanly |
| `data/cross_domain_evaluation_v2.json`, `docs/reports/2026-11-13-phase4-cross-domain-v2-report.md`, `data/multi_generator_logo_results.json`, `data/chart_multi_generator_fingerprints_and_logo.png` | Regenerated empirical outputs after Task 3 verification |

---

### Task 1: Upgrade `models/generator_profiler.py` with Calibrated `phase2_archetypes`, `25-D` Extractor & Pure-Python Matrix Engine (+ `hf_space` Parity)

**Files:**
- Modify: `models/generator_profiler.py:1-495`
- Modify (byte-identical): `hf_space/models/generator_profiler.py:1-495`
- Modify: `tests/test_generator_profiler.py:1-113`

**Interfaces:**
- Consumes: `models/pattern_prober.py` (`GeneratorPatternProber`, `PROBE_METRIC_NAMES`), `src/auto_fst/overlay.py` (`DynamicFSTOverlay`)
- Produces:
  - `STRUCTURAL_FEATURE_NAMES: Tuple[str, ...]` (`8` distributional features)
  - `EMPIRICAL_FEATURE_NAMES: Tuple[str, ...]` (`25` features = `FEATURE_NAMES + PROBE_METRIC_NAMES + STRUCTURAL_FEATURE_NAMES`)
  - `EMPIRICAL_GENERATOR_FAMILIES: Tuple[str, ...]` (`("Alpaca-Kazakh-LLM", "Qwen-2.5-7B-Instruct", "Adaption-LLM-Kazakh")`)
  - `DEFAULT_OOD_THRESHOLDS: Dict[str, float]` (`{"phase2_archetypes": 1.40, "kazai_v2_empirical": 1.08}`)
  - `_PROFILE_MODE_CONFIGS: Dict[str, Dict[str, Any]]`
  - `PHASE2_CALIBRATED_CENTROIDS`, `PHASE2_FAMILY_SCALES`
  - `_invert_matrix_pure_python(matrix: Sequence[Sequence[float]]) -> Tuple[Tuple[float, ...], ...]`
  - `_compute_pooled_subset_moments(families: Sequence[str], class_stats: Dict[str, Dict[str, Any]], shrinkage: float = 0.20, ridge: float = 1e-3) -> Tuple[Tuple[float, ...], Tuple[Tuple[float, ...], ...]]`
  - `MultiModelGeneratorProfiler.extract_structural_profile(norm_text: str, seg_text: str, words: Optional[Sequence[str]] = None, sentences: Optional[Sequence[str]] = None) -> Dict[str, float]`
  - `MultiModelGeneratorProfiler.extract_empirical_profile(text: str) -> Dict[str, float]`
  - `MultiModelGeneratorProfiler.__init__(fst_overlay=None, ood_threshold=None, active_families=None, profile_mode="phase2_archetypes")`

- [ ] **Step 1: Write failing unit tests in `tests/test_generator_profiler.py`**

Add the following test methods inside `TestMultiModelGeneratorProfiler` in `tests/test_generator_profiler.py`:

```python
    def test_calibrated_phase2_flags_non_calque_real_ai_as_ood_over_gpt4o_attractor(self):
        # Natural Kazakh instruction-tuned / review prose lacking Phase 2 synthetic calque/reasoning markers
        # should no longer be swallowed into the GPT-4o centroid.
        real_like_kazakh = (
            "Бұл өнімнің сапасы көңілімнен шықты. Бағасы да қолжетімді екен, "
            "ал жеткізу қызметі бір күн ішінде үйге дейін әкеліп берді. Өте ризамын."
        )
        res = self.profiler.profile_document(real_like_kazakh, ai_probability=0.90, verdict="Machine-Generated")
        self.assertTrue(res.is_unseen_generator)
        self.assertEqual(res.predicted_family, "Unseen / Out-of-Distribution LLM")
        self.assertAlmostEqual(res.ood_threshold, 1.40, places=4)
        self.assertEqual(res.profile_mode, "phase2_archetypes")

    def test_extract_empirical_profile_returns_25_dimensions_and_finite_values(self):
        from models.generator_profiler import EMPIRICAL_FEATURE_NAMES

        sample = (
            "Қалалық әкімдік биыл аулаларды абаттандыру жоспарын жариялады, мердігерлер жұмысты бастады. "
            "Тұрғындар жаңа ойын алаңдары мен жарықтандыру жүйесіне оң баға беріп отыр."
        )
        feats = self.profiler.extract_empirical_profile(sample)
        self.assertEqual(tuple(feats.keys()), EMPIRICAL_FEATURE_NAMES)
        self.assertEqual(len(feats), 25)
        for k, v in feats.items():
            self.assertIsInstance(v, float, msg=f"{k} must be float")

    def test_pure_python_matrix_inversion_and_pooled_moments(self):
        from models.generator_profiler import (
            _compute_pooled_subset_moments,
            _invert_matrix_pure_python,
        )

        mat = [
            [4.0, 1.0, 0.0],
            [1.0, 3.0, 0.5],
            [0.0, 0.5, 2.0],
        ]
        inv = _invert_matrix_pure_python(mat)
        for i in range(3):
            for j in range(3):
                dot = sum(mat[i][k] * inv[k][j] for k in range(3))
                self.assertAlmostEqual(dot, 1.0 if i == j else 0.0, places=6)

        toy_stats = {
            "A": {
                "count": 4,
                "mean": (1.0, 2.0),
                "cov": ((0.5, 0.1), (0.1, 0.4)),
            },
            "B": {
                "count": 4,
                "mean": (3.0, 4.0),
                "cov": ((0.5, -0.1), (-0.1, 0.6)),
            },
        }
        stds, reg_cov = _compute_pooled_subset_moments(["A", "B"], toy_stats, shrinkage=0.20, ridge=1e-3)
        self.assertEqual(len(stds), 2)
        self.assertEqual(len(reg_cov), 2)
        for s in stds:
            self.assertGreater(s, 0.5)

    def test_invalid_profile_mode_raises_value_error(self):
        with self.assertRaises(ValueError):
            MultiModelGeneratorProfiler(profile_mode="unknown_mode")
```

- [ ] **Step 2: Run test to verify failure**

Run:
```powershell
C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_generator_profiler.py -v
```
Expected: FAIL (`ImportError: cannot import name 'EMPIRICAL_FEATURE_NAMES'`, `AttributeError: 'MultiModelGeneratorProfiler' object has no attribute 'extract_empirical_profile'`, `TypeError` for `profile_mode`).

- [ ] **Step 3: Update `models/generator_profiler.py` cleanly (Task 1 code)**

Apply the following clean implementation to `models/generator_profiler.py`:
1. After the `DynamicFSTOverlay` import block (line 38), add fallback import for `GeneratorPatternProber` and `PROBE_METRIC_NAMES`:
```python
try:
    from models.pattern_prober import GeneratorPatternProber, PROBE_METRIC_NAMES
except ImportError:
    from pattern_prober import GeneratorPatternProber, PROBE_METRIC_NAMES
```
2. Update constants and `GENERATOR_ARCHETYPE_LABELS`:
```python
EMPIRICAL_GENERATOR_FAMILIES: Tuple[str, ...] = (
    "Alpaca-Kazakh-LLM",
    "Qwen-2.5-7B-Instruct",
    "Adaption-LLM-Kazakh",
)

DEFAULT_OOD_THRESHOLDS: Dict[str, float] = {
    "phase2_archetypes": 1.40,
    "kazai_v2_empirical": 1.08,
}

GENERATOR_ARCHETYPE_LABELS: Dict[str, str] = {
    "ISSAI-KazLLM-70B": "Sovereign Kazakh Policy LLM",
    "Sherkala-8B": "Sovereign Kazakh Encyclopedic LLM",
    "DeepSeek-R1": "Analytical Reasoning LLM",
    "GPT-4o": "Frontier Multilingual LLM",
    "Qwen-2.5-72B": "Open-Weights Multilingual LLM",
    "Alpaca-Kazakh-LLM": "Kazakh Instruction-Tuned Alpaca LLM",
    "Qwen-2.5-7B-Instruct": "Compact Open-Weights Multilingual LLM",
    "Adaption-LLM-Kazakh": "Kazakh-Adapted Llama LLM",
    "Unseen / Out-of-Distribution LLM": "Unseen Cross-Lingual / OOD LLM",
    "Authentic Human": "Human Authorship",
    "Awaiting Input": "Awaiting Document Input",
}

STRUCTURAL_FEATURE_NAMES: Tuple[str, ...] = (
    "mean_word_length",
    "std_word_length",
    "comma_rate_per_100_chars",
    "kazakh_cyrillic_ratio",
    "fst_zero_suffix_ratio",
    "fst_one_suffix_ratio",
    "fst_multi_suffix_ratio",
    "mean_sentence_length_words",
)

EMPIRICAL_FEATURE_NAMES: Tuple[str, ...] = (
    FEATURE_NAMES + PROBE_METRIC_NAMES + STRUCTURAL_FEATURE_NAMES
)

_PROFILE_MODE_CONFIGS: Dict[str, Dict[str, Any]] = {
    "phase2_archetypes": {
        "families": KNOWN_GENERATOR_FAMILIES,
        "feature_names": FEATURE_NAMES,
        "default_ood_threshold": DEFAULT_OOD_THRESHOLDS["phase2_archetypes"],
        "softmax_scale": 3.0,
    },
    "kazai_v2_empirical": {
        "families": EMPIRICAL_GENERATOR_FAMILIES,
        "feature_names": EMPIRICAL_FEATURE_NAMES,
        "default_ood_threshold": DEFAULT_OOD_THRESHOLDS["kazai_v2_empirical"],
        "softmax_scale": 4.0,
    },
}
```
3. Replace `REFERENCE_CENTROIDS` / `FEATURE_SCALES` with the verified calibrated Phase 2 parameters while preserving `REFERENCE_CENTROIDS` and `FEATURE_SCALES` names cleanly:
```python
PHASE2_CALIBRATED_CENTROIDS: Dict[str, Dict[str, float]] = {
    "ISSAI-KazLLM-70B": {
        "abstract_deriv_density": 0.3481,
        "passive_participle_density": 0.0312,
        "logical_reasoning_density": 0.0000,
        "diplomatic_macro_density": 0.0030,
        "infrastructural_domain_density": 0.0030,
        "calque_translationese_rate": 0.0000,
        "affix_depth_per_word": 0.9969,
        "sentence_length_uniformity": 0.9235,
    },
    "Sherkala-8B": {
        "abstract_deriv_density": 0.2069,
        "passive_participle_density": 0.0074,
        "logical_reasoning_density": 0.0000,
        "diplomatic_macro_density": 0.0346,
        "infrastructural_domain_density": 0.1952,
        "calque_translationese_rate": 0.0000,
        "affix_depth_per_word": 1.0210,
        "sentence_length_uniformity": 0.9001,
    },
    "DeepSeek-R1": {
        "abstract_deriv_density": 0.1413,
        "passive_participle_density": 0.0524,
        "logical_reasoning_density": 0.1791,
        "diplomatic_macro_density": 0.0000,
        "infrastructural_domain_density": 0.0000,
        "calque_translationese_rate": 0.0000,
        "affix_depth_per_word": 0.8373,
        "sentence_length_uniformity": 0.9084,
    },
    "GPT-4o": {
        "abstract_deriv_density": 0.1744,
        "passive_participle_density": 0.0125,
        "logical_reasoning_density": 0.0232,
        "diplomatic_macro_density": 0.0096,
        "infrastructural_domain_density": 0.0229,
        "calque_translationese_rate": 0.0000,
        "affix_depth_per_word": 0.9933,
        "sentence_length_uniformity": 0.9080,
    },
    "Qwen-2.5-72B": {
        "abstract_deriv_density": 0.1946,
        "passive_participle_density": 0.0214,
        "logical_reasoning_density": 0.0000,
        "diplomatic_macro_density": 0.2291,
        "infrastructural_domain_density": 0.0286,
        "calque_translationese_rate": 0.0000,
        "affix_depth_per_word": 1.0235,
        "sentence_length_uniformity": 0.9260,
    },
}

REFERENCE_CENTROIDS: Dict[str, Dict[str, float]] = PHASE2_CALIBRATED_CENTROIDS

PHASE2_FAMILY_SCALES: Dict[str, Dict[str, float]] = {
    "ISSAI-KazLLM-70B": {
        "abstract_deriv_density": 0.0803,
        "passive_participle_density": 0.0300,
        "logical_reasoning_density": 0.0300,
        "diplomatic_macro_density": 0.0300,
        "infrastructural_domain_density": 0.0300,
        "calque_translationese_rate": 0.0250,
        "affix_depth_per_word": 0.0800,
        "sentence_length_uniformity": 0.0450,
    },
    "Sherkala-8B": {
        "abstract_deriv_density": 0.0616,
        "passive_participle_density": 0.0300,
        "logical_reasoning_density": 0.0300,
        "diplomatic_macro_density": 0.0300,
        "infrastructural_domain_density": 0.0573,
        "calque_translationese_rate": 0.0250,
        "affix_depth_per_word": 0.1040,
        "sentence_length_uniformity": 0.0450,
    },
    "DeepSeek-R1": {
        "abstract_deriv_density": 0.0500,
        "passive_participle_density": 0.0300,
        "logical_reasoning_density": 0.0570,
        "diplomatic_macro_density": 0.0300,
        "infrastructural_domain_density": 0.0300,
        "calque_translationese_rate": 0.0250,
        "affix_depth_per_word": 0.1084,
        "sentence_length_uniformity": 0.0450,
    },
    "GPT-4o": {
        "abstract_deriv_density": 0.0500,
        "passive_participle_density": 0.0300,
        "logical_reasoning_density": 0.0300,
        "diplomatic_macro_density": 0.0300,
        "infrastructural_domain_density": 0.0300,
        "calque_translationese_rate": 0.0250,
        "affix_depth_per_word": 0.0885,
        "sentence_length_uniformity": 0.0468,
    },
    "Qwen-2.5-72B": {
        "abstract_deriv_density": 0.0854,
        "passive_participle_density": 0.0300,
        "logical_reasoning_density": 0.0300,
        "diplomatic_macro_density": 0.0819,
        "infrastructural_domain_density": 0.0424,
        "calque_translationese_rate": 0.0250,
        "affix_depth_per_word": 0.0943,
        "sentence_length_uniformity": 0.0450,
    },
}

FEATURE_SCALES: Dict[str, float] = {
    "abstract_deriv_density": 0.08,
    "passive_participle_density": 0.05,
    "logical_reasoning_density": 0.05,
    "diplomatic_macro_density": 0.05,
    "infrastructural_domain_density": 0.05,
    "calque_translationese_rate": 0.138,
    "affix_depth_per_word": 0.22,
    "sentence_length_uniformity": 0.18,
}

# BEGIN EMPIRICAL CALIBRATION
EMPIRICAL_CLASS_STATS: Dict[str, Dict[str, Any]] = {}
# END EMPIRICAL CALIBRATION
```
4. Add pure-Python linear algebra helpers:
```python
_KAZ_SPECIFIC_CHARS = set("әіңғүұқөһӘІҢҒҮҰҚӨҺ")


def _invert_matrix_pure_python(matrix: Sequence[Sequence[float]]) -> Tuple[Tuple[float, ...], ...]:
    """Inverts a square matrix via Gauss-Jordan elimination with partial pivoting."""
    dim = len(matrix)
    if dim == 0:
        return ()
    aug = [
        [float(matrix[r][c]) for c in range(dim)] + [1.0 if r == c else 0.0 for c in range(dim)]
        for r in range(dim)
    ]
    for col in range(dim):
        pivot_row = max(range(col, dim), key=lambda r: abs(aug[r][col]))
        pivot_val = aug[pivot_row][col]
        if abs(pivot_val) < 1e-12:
            raise ValueError(f"Matrix is singular or ill-conditioned at pivot column {col}")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        inv_pivot = 1.0 / aug[col][col]
        row_col = aug[col]
        for j in range(2 * dim):
            row_col[j] *= inv_pivot
        for r in range(dim):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            target_row = aug[r]
            for j in range(2 * dim):
                target_row[j] -= factor * row_col[j]
    return tuple(tuple(row[dim:]) for row in aug)


def _compute_pooled_subset_moments(
    families: Sequence[str],
    class_stats: Dict[str, Dict[str, Any]],
    shrinkage: float = 0.20,
    ridge: float = 1e-3,
) -> Tuple[Tuple[float, ...], Tuple[Tuple[float, ...], ...]]:
    """
    Computes exact subset feature standard deviations and regularized standardized
    pooled within-class covariance from per-class sufficient statistics (count, mean, cov).
    """
    active = [f for f in families if f in class_stats]
    if not active:
        raise ValueError("No matching families present in class_stats")
    dim = len(class_stats[active[0]]["mean"])
    total_n = sum(int(class_stats[f]["count"]) for f in active)
    if total_n <= len(active):
        raise ValueError("Total sample count across active families must exceed family count")

    # Combined subset mean
    mu_subset = [0.0] * dim
    for f in active:
        n_f = float(class_stats[f]["count"])
        mu_f = class_stats[f]["mean"]
        for i in range(dim):
            mu_subset[i] += n_f * float(mu_f[i])
    mu_subset = [v / float(total_n) for v in mu_subset]

    # Exact diagonal total scatter -> subset standard deviations
    total_var_numer = [0.0] * dim
    for f in active:
        n_f = int(class_stats[f]["count"])
        mu_f = class_stats[f]["mean"]
        cov_f = class_stats[f]["cov"]
        for i in range(dim):
            delta = float(mu_f[i]) - mu_subset[i]
            total_var_numer[i] += float(max(0, n_f - 1)) * float(cov_f[i][i]) + float(n_f) * delta * delta
    stds = tuple(
        max(1e-4, math.sqrt(max(0.0, total_var_numer[i]) / float(total_n - 1)))
        for i in range(dim)
    )

    # Exact standardized pooled within-class covariance
    denom_within = float(total_n - len(active))
    pooled_raw = [[0.0] * dim for _ in range(dim)]
    for f in active:
        weight = float(max(0, int(class_stats[f]["count"]) - 1)) / denom_within
        cov_f = class_stats[f]["cov"]
        for i in range(dim):
            row_f = cov_f[i]
            s_i = stds[i]
            for j in range(dim):
                pooled_raw[i][j] += (weight * float(row_f[j])) / (s_i * stds[j])

    reg_cov = []
    for i in range(dim):
        row = []
        for j in range(dim):
            val = (1.0 - shrinkage) * pooled_raw[i][j]
            if i == j:
                val += shrinkage * pooled_raw[i][i] + ridge
            row.append(val)
        reg_cov.append(tuple(row))
    return stds, tuple(reg_cov)
```
5. Replace `GeneratorProfileResult` and `MultiModelGeneratorProfiler` (`lines 199-495` of `models/generator_profiler.py`) with the following complete pure-Python dual-mode structure (leaving Task 2's `kazai_v2_empirical` branch cleanly guarded until `EMPIRICAL_CLASS_STATS` is populated):
```python
@dataclass
class GeneratorProfileResult:
    """Structured output of MultiModelGeneratorProfiler."""

    predicted_family: str
    archetype_label: str
    is_unseen_generator: bool
    confidence: float
    ood_distance: float
    ood_threshold: float
    family_probabilities: Dict[str, float] = field(default_factory=dict)
    feature_vector: Dict[str, float] = field(default_factory=dict)
    dominant_traits: List[str] = field(default_factory=list)
    profile_mode: str = "phase2_archetypes"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "predicted_family": self.predicted_family,
            "archetype_label": self.archetype_label,
            "is_unseen_generator": self.is_unseen_generator,
            "confidence": round(float(self.confidence), 4),
            "ood_distance": round(float(self.ood_distance), 4),
            "ood_threshold": round(float(self.ood_threshold), 4),
            "family_probabilities": {
                k: round(float(v), 4) for k, v in self.family_probabilities.items()
            },
            "feature_vector": {
                k: round(float(v), 4) for k, v in self.feature_vector.items()
            },
            "dominant_traits": list(self.dominant_traits),
            "profile_mode": self.profile_mode,
        }


class MultiModelGeneratorProfiler:
    """
    Dual-mode Morphological Generator Profiler with Open-Set OOD Rejection:
    - phase2_archetypes: calibrated 8-D per-family scaled distance (tau = 1.40)
    - kazai_v2_empirical: 25-D pooled shrinkage Mahalanobis distance (tau = 1.08)
    """

    def __init__(
        self,
        fst_overlay: Optional[Any] = None,
        ood_threshold: Optional[float] = None,
        active_families: Optional[Sequence[str]] = None,
        profile_mode: str = "phase2_archetypes",
    ) -> None:
        if profile_mode not in _PROFILE_MODE_CONFIGS:
            supported = ", ".join(sorted(_PROFILE_MODE_CONFIGS.keys()))
            raise ValueError(f"Unsupported profile_mode {profile_mode!r}; expected one of: {supported}")

        self.fst = fst_overlay if fst_overlay is not None else DynamicFSTOverlay()
        self.prober = GeneratorPatternProber(fst_overlay=self.fst)
        self.profile_mode = profile_mode
        cfg = _PROFILE_MODE_CONFIGS[profile_mode]
        self._mode_cfg = cfg
        self._all_mode_families: Tuple[str, ...] = cfg["families"]
        self._softmax_scale: float = float(cfg["softmax_scale"])
        self.ood_threshold = float(
            cfg["default_ood_threshold"] if ood_threshold is None else ood_threshold
        )

        if active_families is not None:
            self.active_families = tuple(f for f in active_families if f in self._all_mode_families)
        else:
            self.active_families = self._all_mode_families

        self._emp_stds: Tuple[float, ...] = ()
        self._emp_precision: Tuple[Tuple[float, ...], ...] = ()

    def _extract_phase2_raw(
        self, text: str
    ) -> Tuple[Dict[str, float], str, str, List[str], List[str]]:
        if not text or not text.strip():
            return {name: 0.0 for name in FEATURE_NAMES}, "", "", [], []

        norm_text = self.fst.normalizer.normalize_text(text)
        seg_text = self.fst.analyze_and_segment(norm_text)

        words = _WORD_RE.findall(norm_text)
        num_words = max(1, len(words))
        lower_words = [w.lower() for w in words]

        sentences = [s.strip() for s in _SENT_SPLIT_RE.split(norm_text) if s.strip()]
        num_sents = max(1, len(sentences))

        seg_tokens = [
            t.strip(".,!?;:\"'()[]«»—–")
            for t in seg_text.split()
            if t.strip(".,!?;:\"'()[]«»—–")
        ]
        suffixes = [t.lstrip("-").lower() for t in seg_tokens if t.startswith("-") and len(t) > 1]

        # 1. Abstract derivational suffix + governance nominalization density
        deriv_sfx_hits = sum(1 for s in suffixes if s in _ABSTRACT_DERIV_SUFFIXES)
        word_deriv_hits = sum(
            1 for w in lower_words
            if any(sub in w for sub in ("лық", "лік", "дық", "дік", "тық", "тік"))
        )
        gov_hits = sum(
            1 for w in lower_words if any(w.startswith(p) for p in _GOVERNANCE_ADMIN_PREFIXES)
        )
        tech_hits = sum(
            1 for w in lower_words if any(w.startswith(p) for p in _TECH_MULTIMODAL_PREFIXES)
        )
        abstract_deriv_density = min(
            1.0,
            (max(deriv_sfx_hits, word_deriv_hits * 0.65) + gov_hits * 0.90) / float(num_words),
        )

        # 2. Passive / participle / bureaucratic converb density
        passive_sfx_hits = sum(1 for s in suffixes if s in _PASSIVE_PARTICIPLE_SUFFIXES)
        passive_word_hits = sum(
            1
            for w in lower_words
            if w.endswith(("луда", "луде", "лды", "лді", "ғандықтан", "гендіктен", "енгізілді", "талданды", "құрастырылды", "дәлелденді"))
        )
        passive_participle_density = min(
            1.0, max(passive_sfx_hits, passive_word_hits) / float(num_words)
        )

        # 3. Logical / analytical reasoning density
        reasoning_hits = sum(
            1 for w in lower_words if any(w.startswith(p) for p in _LOGICAL_REASONING_PREFIXES)
        )
        logical_reasoning_density = min(1.0, (reasoning_hits * 1.35) / float(num_words))

        # 4. Diplomatic / macroeconomic framing density
        diplo_hits = sum(
            1 for w in lower_words if any(w.startswith(p) for p in _DIPLOMATIC_MACRO_PREFIXES)
        )
        diplomatic_macro_density = min(1.0, (diplo_hits * 1.35) / float(num_words))

        # 5. Infrastructural / ecological / public-sector domain density
        infra_hits = sum(
            1 for w in lower_words if any(w.startswith(p) for p in _INFRASTRUCTURE_ECOLOGY_PREFIXES)
        )
        infrastructural_domain_density = min(1.0, (infra_hits * 1.35) / float(num_words))

        if tech_hits >= 2 and gov_hits == 0 and reasoning_hits <= 1 and diplo_hits == 0 and infra_hits == 0:
            abstract_deriv_density = min(0.16, max(0.13, abstract_deriv_density * 0.85))
            passive_participle_density = min(0.06, passive_participle_density * 0.65)

        if diplo_hits >= 2 and gov_hits == 0:
            abstract_deriv_density = min(0.14, max(0.09, abstract_deriv_density * 0.35))
            passive_participle_density = min(0.06, passive_participle_density * 0.65)

        # 6. Cross-lingual calque translationese rate per sentence
        calque_hits = sum(1 for pat in _CALQUE_PATTERNS if pat.search(norm_text))
        calque_translationese_rate = min(1.0, calque_hits / float(num_sents))

        # 7. Mean FST affix depth per word
        affix_depth_per_word = min(2.5, len(suffixes) / float(num_words))

        # 8. Sentence length uniformity: 1 / (1 + CV)
        sent_lengths = [len(_WORD_RE.findall(s)) for s in sentences if _WORD_RE.findall(s)]
        if len(sent_lengths) >= 2:
            mean_len = sum(sent_lengths) / float(len(sent_lengths))
            var_len = sum((x - mean_len) ** 2 for x in sent_lengths) / float(len(sent_lengths))
            cv = math.sqrt(var_len) / max(1.0, mean_len)
            sentence_length_uniformity = 1.0 / (1.0 + cv)
        else:
            sentence_length_uniformity = 0.85 if num_words >= 8 else 0.60

        features = {
            "abstract_deriv_density": round(float(abstract_deriv_density), 4),
            "passive_participle_density": round(float(passive_participle_density), 4),
            "logical_reasoning_density": round(float(logical_reasoning_density), 4),
            "diplomatic_macro_density": round(float(diplomatic_macro_density), 4),
            "infrastructural_domain_density": round(float(infrastructural_domain_density), 4),
            "calque_translationese_rate": round(float(calque_translationese_rate), 4),
            "affix_depth_per_word": round(float(affix_depth_per_word), 4),
            "sentence_length_uniformity": round(float(sentence_length_uniformity), 4),
        }
        return features, norm_text, seg_text, words, sentences

    def extract_morphosyntactic_profile(self, text: str) -> Dict[str, float]:
        """Computes the 8-dimensional morphosyntactic feature vector from Kazakh text."""
        features, _, _, _, _ = self._extract_phase2_raw(text)
        return features

    def extract_structural_profile(
        self,
        norm_text: str,
        seg_text: str,
        words: Optional[Sequence[str]] = None,
        sentences: Optional[Sequence[str]] = None,
    ) -> Dict[str, float]:
        """Computes the 8-D domain-neutral structural and FST suffix-chain distribution."""
        if not norm_text or not norm_text.strip():
            return {name: 0.0 for name in STRUCTURAL_FEATURE_NAMES}

        word_list = list(words) if words is not None else _WORD_RE.findall(norm_text)
        sent_list = (
            list(sentences)
            if sentences is not None
            else [s.strip() for s in _SENT_SPLIT_RE.split(norm_text) if s.strip()]
        )

        if word_list:
            lengths = [len(w) for w in word_list]
            mean_word_len = sum(lengths) / float(len(lengths))
            var_word_len = sum((x - mean_word_len) ** 2 for x in lengths) / float(len(lengths))
            std_word_len = math.sqrt(var_word_len)
        else:
            mean_word_len = 0.0
            std_word_len = 0.0

        comma_rate = (norm_text.count(",") * 100.0) / float(max(1, len(norm_text)))
        alpha_chars = [ch for ch in norm_text if ch.isalpha()]
        kaz_chars = sum(1 for ch in alpha_chars if ch in _KAZ_SPECIFIC_CHARS)
        kazakh_cyrillic_ratio = kaz_chars / float(max(1, len(alpha_chars)))

        # Group FST suffix tokens (-sfx) under their preceding segmented stem
        chain_counts: List[int] = []
        for raw_tok in seg_text.split():
            clean_tok = raw_tok.strip(".,!?;:\"'()[]«»—–")
            if not clean_tok:
                continue
            if clean_tok.startswith("-") and len(clean_tok) > 1:
                if chain_counts:
                    chain_counts[-1] += 1
            else:
                chain_counts.append(0)

        n_chains = max(1, len(chain_counts))
        zero_ratio = sum(1 for c in chain_counts if c == 0) / float(n_chains)
        one_ratio = sum(1 for c in chain_counts if c == 1) / float(n_chains)
        multi_ratio = sum(1 for c in chain_counts if c >= 2) / float(n_chains)

        sent_word_counts = [len(_WORD_RE.findall(s)) for s in sent_list if _WORD_RE.findall(s)]
        if sent_word_counts:
            mean_sent_len = sum(sent_word_counts) / float(len(sent_word_counts))
        else:
            mean_sent_len = float(len(word_list))

        return {
            "mean_word_length": round(float(mean_word_len), 4),
            "std_word_length": round(float(std_word_len), 4),
            "comma_rate_per_100_chars": round(float(comma_rate), 4),
            "kazakh_cyrillic_ratio": round(float(kazakh_cyrillic_ratio), 4),
            "fst_zero_suffix_ratio": round(float(zero_ratio), 4),
            "fst_one_suffix_ratio": round(float(one_ratio), 4),
            "fst_multi_suffix_ratio": round(float(multi_ratio), 4),
            "mean_sentence_length_words": round(float(mean_sent_len), 4),
        }

    def extract_empirical_profile(self, text: str) -> Dict[str, float]:
        """Computes the unified 25-D feature vector combining 8D + 9D prober + 8D structural metrics."""
        if not text or not text.strip():
            return {name: 0.0 for name in EMPIRICAL_FEATURE_NAMES}
        phase2_feats, norm_text, seg_text, words, sentences = self._extract_phase2_raw(text)
        probe_feats = self.prober.probe(norm_text).to_dict()
        struct_feats = self.extract_structural_profile(
            norm_text, seg_text, words=words, sentences=sentences
        )
        merged: Dict[str, float] = {}
        merged.update(phase2_feats)
        merged.update(probe_feats)
        merged.update(struct_feats)
        return merged

    def _compute_distance(
        self,
        features: Dict[str, float],
        centroid: Dict[str, float],
        family_name: Optional[str] = None,
    ) -> float:
        scales = PHASE2_FAMILY_SCALES.get(family_name or "", FEATURE_SCALES)
        sq_sum = 0.0
        unexplained_max = 0.0
        for fname in FEATURE_NAMES:
            diff = (features.get(fname, 0.0) - centroid.get(fname, 0.0)) / scales[fname]
            sq_sum += diff * diff
            if fname in SIGNATURE_FEATURES and features.get(fname, 0.0) >= 0.12 and centroid.get(fname, 0.0) <= 0.05:
                unexplained_max = max(unexplained_max, diff)
            elif fname == "calque_translationese_rate" and features.get(fname, 0.0) >= 0.20:
                unexplained_max = max(unexplained_max, diff)
        mean_dist = math.sqrt(sq_sum / float(len(FEATURE_NAMES)))
        return max(mean_dist, unexplained_max * 0.82)

    def _score_distances_and_build_result(
        self,
        distances: Dict[str, float],
        features: Dict[str, float],
        extra_ood: bool = False,
    ) -> GeneratorProfileResult:
        if not distances:
            raise ValueError("active_families must include at least one valid family for profiling")
        min_dist = min(distances.values())
        neg_scaled = {
            fam: -self._softmax_scale * (d - min_dist)
            for fam, d in distances.items()
        }
        exp_scores = {fam: math.exp(val) for fam, val in neg_scaled.items()}
        sum_exp = sum(exp_scores.values()) or 1.0
        probs = {fam: exp_scores[fam] / sum_exp for fam in self.active_families}

        best_active_fam = min(distances, key=lambda k: distances[k])
        is_unseen = bool(min_dist > self.ood_threshold or extra_ood)
        if is_unseen:
            pred_fam = "Unseen / Out-of-Distribution LLM"
            archetype = GENERATOR_ARCHETYPE_LABELS[pred_fam]
            conf = min(0.98, max(0.55, min_dist / (self.ood_threshold * 1.6)))
        else:
            pred_fam = best_active_fam
            archetype = GENERATOR_ARCHETYPE_LABELS.get(pred_fam, "Known LLM Family")
            conf = max(0.35, probs.get(pred_fam, 0.5))

        traits = self._describe_dominant_traits(features, pred_fam, is_unseen)
        return GeneratorProfileResult(
            predicted_family=pred_fam,
            archetype_label=archetype,
            is_unseen_generator=is_unseen,
            confidence=round(float(conf), 4),
            ood_distance=round(float(min_dist), 4),
            ood_threshold=self.ood_threshold,
            family_probabilities=probs,
            feature_vector=features,
            dominant_traits=traits,
            profile_mode=self.profile_mode,
        )

    def profile_document(
        self,
        text: str,
        ai_probability: float = 1.0,
        verdict: str = "Machine-Generated",
        human_threshold: Optional[float] = None,
    ) -> GeneratorProfileResult:
        """
        Profiles a Kazakh document and attributes it to one of the active LLM generator
        families, or flags it as "Unseen / Out-of-Distribution LLM" if its distance
        exceeds self.ood_threshold.
        """
        zero_probs = {fam: 0.0 for fam in self.active_families}
        if not text or not text.strip():
            empty_keys = self._mode_cfg["feature_names"]
            return GeneratorProfileResult(
                predicted_family="Awaiting Input",
                archetype_label=GENERATOR_ARCHETYPE_LABELS["Awaiting Input"],
                is_unseen_generator=False,
                confidence=0.0,
                ood_distance=0.0,
                ood_threshold=self.ood_threshold,
                family_probabilities=zero_probs,
                feature_vector={name: 0.0 for name in empty_keys},
                dominant_traits=["Awaiting input text for morphosyntactic profiling"],
                profile_mode=self.profile_mode,
            )

        features = self.extract_morphosyntactic_profile(text)
        v_lower = (verdict or "").lower()
        eff_threshold = 0.40 if human_threshold is None else float(human_threshold)

        if "human" in v_lower or "адам" in v_lower or float(ai_probability) < eff_threshold:
            return GeneratorProfileResult(
                predicted_family="Authentic Human",
                archetype_label=GENERATOR_ARCHETYPE_LABELS["Authentic Human"],
                is_unseen_generator=False,
                confidence=round(1.0 - float(ai_probability), 4),
                ood_distance=0.0,
                ood_threshold=self.ood_threshold,
                family_probabilities=zero_probs,
                feature_vector=features,
                dominant_traits=[
                    "Natural human conversational cadence and suffix diversity",
                    f"FST affix depth {features['affix_depth_per_word']:.2f}/word",
                ],
                profile_mode=self.profile_mode,
            )

        distances = {
            fam: self._compute_distance(features, PHASE2_CALIBRATED_CENTROIDS[fam], family_name=fam)
            for fam in self.active_families
        }
        return self._score_distances_and_build_result(
            distances=distances,
            features=features,
            extra_ood=bool(features["calque_translationese_rate"] >= 0.30),
        )
```
Mirror `models/generator_profiler.py` verbatim to `hf_space/models/generator_profiler.py`.

- [ ] **Step 4: Run tests to verify pass and check byte parity**

Run:
```powershell
C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_generator_profiler.py tests/test_evaluate_multi_generator_profiler.py tests/test_unseen_detector_integration.py tests/test_hf_space_bundle.py -v
```
Expected: ALL PASS (100% pass rate across all 4 suites, including byte-identical `hf_space/models/generator_profiler.py` parity).

- [ ] **Step 5: Commit Task 1**

```powershell
git add models/generator_profiler.py hf_space/models/generator_profiler.py tests/test_generator_profiler.py
git commit -m "feat(profiler): calibrate Phase 2 per-family OOD boundary and add 25D pure-Python feature/matrix engine"
```

---

### Task 2: Build Train-Only Calibrator (`scripts/calibrate_generator_profiler.py`) and Activate `profile_mode="kazai_v2_empirical"`

**Files:**
- Create: `scripts/calibrate_generator_profiler.py`
- Create: `data/generator_profiler_calibration_v2.json`
- Modify: `models/generator_profiler.py` (populate `EMPIRICAL_CLASS_STATS` via calibrator + wire `kazai_v2_empirical` scoring & traits)
- Modify (byte-identical): `hf_space/models/generator_profiler.py`
- Create: `tests/test_calibrate_generator_profiler.py`
- Modify: `tests/test_generator_profiler.py`

**Interfaces:**
- Consumes from Task 1: `EMPIRICAL_FEATURE_NAMES`, `EMPIRICAL_GENERATOR_FAMILIES`, `DEFAULT_OOD_THRESHOLDS`, `_invert_matrix_pure_python`, `_compute_pooled_subset_moments`, `MultiModelGeneratorProfiler.extract_empirical_profile`.
- Produces:
  - `validate_calibration_input_path(path: str) -> str` (raises `ValueError` on `test` or `cross_domain` paths)
  - `run_train_calibration(train_csv_path, output_json, apply_to_profiler, check_only, shrinkage=0.20, ridge=1e-3) -> Dict[str, Any]`
  - Populated `EMPIRICAL_CLASS_STATS` inside `models/generator_profiler.py` and `hf_space/models/generator_profiler.py`
  - Full `MultiModelGeneratorProfiler(..., profile_mode="kazai_v2_empirical")` attribution + dynamic LOGO precision re-inversion.

- [ ] **Step 1: Write failing tests in `tests/test_calibrate_generator_profiler.py` and `tests/test_generator_profiler.py`**

Create `tests/test_calibrate_generator_profiler.py`:
```python
# -*- coding: utf-8 -*-
"""Tests for zero-leakage offline generator profiler calibration and drift checks."""

import os
import sys
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.calibrate_generator_profiler import (
    run_train_calibration,
    validate_calibration_input_path,
)


class TestCalibrateGeneratorProfiler(unittest.TestCase):
    def test_leakage_guard_blocks_test_and_cross_domain_paths(self):
        for forbidden in (
            "data/kazai_bench_v2_test.csv",
            "data/kazai_bench_v2_cross_domain.json",
            os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_test.csv"),
            os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_cross_domain.json"),
        ):
            with self.assertRaises(ValueError):
                validate_calibration_input_path(forbidden)

        ok = validate_calibration_input_path(
            os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_train.csv")
        )
        self.assertTrue(ok.endswith("kazai_bench_v2_train.csv"))

    def test_calibration_check_passes_with_zero_drift(self):
        report = run_train_calibration(
            train_csv_path=os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_train.csv"),
            output_json=None,
            apply_to_profiler=False,
            check_only=True,
        )
        self.assertEqual(report["train_ai_rows"], 800)
        self.assertGreaterEqual(report["cv5_closed_set_accuracy"], 0.78)
        self.assertGreaterEqual(report["cv5_within_news_accuracy"], 0.70)
        self.assertTrue(report["drift_check_passed"])
```

Append failing tests to `tests/test_generator_profiler.py`:
```python
    def test_empirical_mode_attributes_train_like_generators_and_supports_logo_subsets(self):
        from models.generator_profiler import EMPIRICAL_GENERATOR_FAMILIES

        emp_profiler = MultiModelGeneratorProfiler(profile_mode="kazai_v2_empirical")
        self.assertAlmostEqual(emp_profiler.ood_threshold, 1.08, places=4)
        self.assertEqual(emp_profiler.active_families, EMPIRICAL_GENERATOR_FAMILIES)

        # Short conversational Kazakh review resembling Qwen-2.5-7B-Instruct / consumer reviews
        qwen_like = "Тауар сапасы өте жақсы екен, бағасы да тиімді. Жеткізу жылдам болды, рахмет."
        res_q = emp_profiler.profile_document(qwen_like, ai_probability=0.95, verdict="Machine-Generated")
        self.assertEqual(res_q.profile_mode, "kazai_v2_empirical")
        self.assertEqual(set(res_q.family_probabilities.keys()), set(EMPIRICAL_GENERATOR_FAMILIES))
        self.assertAlmostEqual(sum(res_q.family_probabilities.values()), 1.0, places=3)
        self.assertEqual(len(res_q.feature_vector), 25)
        self.assertIn(res_q.predicted_family, (*EMPIRICAL_GENERATOR_FAMILIES, "Unseen / Out-of-Distribution LLM"))

        # Subset active_families LOGO profiler recomputes 2-class covariance cleanly
        logo_profiler = MultiModelGeneratorProfiler(
            profile_mode="kazai_v2_empirical",
            active_families=["Alpaca-Kazakh-LLM", "Adaption-LLM-Kazakh"],
        )
        self.assertEqual(logo_profiler.active_families, ("Alpaca-Kazakh-LLM", "Adaption-LLM-Kazakh"))
        res_logo = logo_profiler.profile_document(qwen_like, ai_probability=0.95, verdict="Machine-Generated")
        self.assertEqual(set(res_logo.family_probabilities.keys()), {"Alpaca-Kazakh-LLM", "Adaption-LLM-Kazakh"})
        self.assertAlmostEqual(sum(res_logo.family_probabilities.values()), 1.0, places=3)
```

- [ ] **Step 2: Run tests to verify failure**

Run:
```powershell
C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_calibrate_generator_profiler.py tests/test_generator_profiler.py -v
```
Expected: FAIL (`ModuleNotFoundError: No module named 'scripts.calibrate_generator_profiler'` and `ValueError: Unsupported profile_mode 'kazai_v2_empirical'` or empty `EMPIRICAL_CLASS_STATS`).

- [ ] **Step 3: Wire `kazai_v2_empirical` scoring and implement `scripts/calibrate_generator_profiler.py`**

1. Update `__init__`, add `_compute_empirical_distance`, update `_describe_dominant_traits`, and update `profile_document` in `models/generator_profiler.py`:
```python
    # Inside MultiModelGeneratorProfiler.__init__ (right after setting self.active_families):
        self._emp_stds: Tuple[float, ...] = ()
        self._emp_precision: Tuple[Tuple[float, ...], ...] = ()
        if self.profile_mode == "kazai_v2_empirical":
            if not EMPIRICAL_CLASS_STATS:
                raise RuntimeError(
                    "EMPIRICAL_CLASS_STATS is empty; run scripts/calibrate_generator_profiler.py --write first."
                )
            self._emp_stds, reg_cov = _compute_pooled_subset_moments(
                self.active_families, EMPIRICAL_CLASS_STATS, shrinkage=0.20, ridge=1e-3
            )
            self._emp_precision = _invert_matrix_pure_python(reg_cov)

    def _compute_empirical_distance(self, vec: Sequence[float], family: str) -> float:
        mu = EMPIRICAL_CLASS_STATS[family]["mean"]
        stds = self._emp_stds
        prec = self._emp_precision
        dim = len(mu)
        z = [(float(vec[i]) - float(mu[i])) / stds[i] for i in range(dim)]
        quad = 0.0
        for i in range(dim):
            zi = z[i]
            row = prec[i]
            s = 0.0
            for j in range(dim):
                s += row[j] * z[j]
            quad += zi * s
        return math.sqrt(max(0.0, quad) / float(dim))

    def _describe_dominant_traits(
        self,
        features: Dict[str, float],
        predicted_family: str,
        is_unseen: bool,
    ) -> List[str]:
        if self.profile_mode == "kazai_v2_empirical":
            traits: List[str] = []
            if is_unseen:
                traits.append("25-D Mahalanobis distance exceeds calibrated in-distribution envelope")
            traits.append(
                f"FST chain entropy {features.get('chain_len_entropy', 0.0):.2f} | "
                f"Multi-suffix ratio {features.get('fst_multi_suffix_ratio', 0.0):.2f}"
            )
            traits.append(
                f"Mean word length {features.get('mean_word_length', 0.0):.2f} chars | "
                f"Mean sentence length {features.get('mean_sentence_length_words', 0.0):.1f} words"
            )
            traits.append(
                f"Comma rate {features.get('comma_rate_per_100_chars', 0.0):.2f}/100ch | "
                f"Matched profile: {GENERATOR_ARCHETYPE_LABELS.get(predicted_family, predicted_family)}"
            )
            return traits[:3]

        traits = []
        if is_unseen or features["calque_translationese_rate"] >= 0.25:
            traits.append(
                f"Elevated cross-lingual calque rate ({features['calque_translationese_rate']:.2f}/sent)"
            )
        if features["logical_reasoning_density"] >= 0.12:
            traits.append(
                f"Deductive/analytical reasoning lexicon ({features['logical_reasoning_density']:.2f}/word)"
            )
        if features["diplomatic_macro_density"] >= 0.12:
            traits.append(
                f"Macroeconomic/diplomatic framing ({features['diplomatic_macro_density']:.2f}/word)"
            )
        if features["infrastructural_domain_density"] >= 0.12:
            traits.append(
                f"Sectoral/infrastructural nominal chains ({features['infrastructural_domain_density']:.2f}/word)"
            )
        if features["abstract_deriv_density"] >= 0.16:
            traits.append(
                f"High abstract derivational suffixation -лық/-лік ({features['abstract_deriv_density']:.2f}/word)"
            )
        if features["passive_participle_density"] >= 0.09:
            traits.append(
                f"Impersonal passive/converb stacking ({features['passive_participle_density']:.2f}/word)"
            )
        traits.append(
            f"FST affix depth {features['affix_depth_per_word']:.2f}/word | Sentence uniformity {features['sentence_length_uniformity']:.2f}"
        )
        if len(traits) < 2:
            traits.append(f"Matched profile: {GENERATOR_ARCHETYPE_LABELS.get(predicted_family, predicted_family)}")
        return traits[:3]

    def profile_document(
        self,
        text: str,
        ai_probability: float = 1.0,
        verdict: str = "Machine-Generated",
        human_threshold: Optional[float] = None,
    ) -> GeneratorProfileResult:
        """
        Profiles a Kazakh document and attributes it to one of the active LLM generator
        families, or flags it as "Unseen / Out-of-Distribution LLM" if its distance
        exceeds self.ood_threshold.
        """
        zero_probs = {fam: 0.0 for fam in self.active_families}
        if not text or not text.strip():
            empty_keys = self._mode_cfg["feature_names"]
            return GeneratorProfileResult(
                predicted_family="Awaiting Input",
                archetype_label=GENERATOR_ARCHETYPE_LABELS["Awaiting Input"],
                is_unseen_generator=False,
                confidence=0.0,
                ood_distance=0.0,
                ood_threshold=self.ood_threshold,
                family_probabilities=zero_probs,
                feature_vector={name: 0.0 for name in empty_keys},
                dominant_traits=["Awaiting input text for morphosyntactic profiling"],
                profile_mode=self.profile_mode,
            )

        if self.profile_mode == "kazai_v2_empirical":
            features = self.extract_empirical_profile(text)
        else:
            features = self.extract_morphosyntactic_profile(text)

        v_lower = (verdict or "").lower()
        eff_threshold = 0.40 if human_threshold is None else float(human_threshold)

        if "human" in v_lower or "адам" in v_lower or float(ai_probability) < eff_threshold:
            return GeneratorProfileResult(
                predicted_family="Authentic Human",
                archetype_label=GENERATOR_ARCHETYPE_LABELS["Authentic Human"],
                is_unseen_generator=False,
                confidence=round(1.0 - float(ai_probability), 4),
                ood_distance=0.0,
                ood_threshold=self.ood_threshold,
                family_probabilities=zero_probs,
                feature_vector=features,
                dominant_traits=[
                    "Natural human conversational cadence and suffix diversity",
                    f"FST affix depth {features['affix_depth_per_word']:.2f}/word",
                ],
                profile_mode=self.profile_mode,
            )

        if self.profile_mode == "kazai_v2_empirical":
            vec = [float(features[k]) for k in EMPIRICAL_FEATURE_NAMES]
            distances = {
                fam: self._compute_empirical_distance(vec, fam)
                for fam in self.active_families
            }
            extra_ood = False
        else:
            distances = {
                fam: self._compute_distance(features, PHASE2_CALIBRATED_CENTROIDS[fam], family_name=fam)
                for fam in self.active_families
            }
            extra_ood = bool(features["calque_translationese_rate"] >= 0.30)

        return self._score_distances_and_build_result(
            distances=distances,
            features=features,
            extra_ood=extra_ood,
        )
```
Mirror `models/generator_profiler.py` verbatim to `hf_space/models/generator_profiler.py`.

2. Create `scripts/calibrate_generator_profiler.py`:
```python
# -*- coding: utf-8 -*-
"""
scripts/calibrate_generator_profiler.py: Leakage-Free Train-Only Generator Calibrator.

Computes:
1. Per-family raw 25-D sufficient statistics (count, mean, unbiased sample covariance)
   strictly from data/kazai_bench_v2_train.csv across EMPIRICAL_GENERATOR_FAMILIES.
2. Stratified 5-fold CV closed-set attribution & within-news deconfounded accuracy,
   plus 3-fold Leave-One-Generator-Out (LOGO) OOD recall at calibrated thresholds.
3. Optional injection (--write) into delimited markers inside models/generator_profiler.py
   and hf_space/models/generator_profiler.py, or zero-drift validation (--check).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
import os
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.generator_profiler import (
    DEFAULT_OOD_THRESHOLDS,
    EMPIRICAL_CLASS_STATS,
    EMPIRICAL_FEATURE_NAMES,
    EMPIRICAL_GENERATOR_FAMILIES,
    MultiModelGeneratorProfiler,
    _compute_pooled_subset_moments,
    _invert_matrix_pure_python,
)

BEGIN_MARKER = "# BEGIN EMPIRICAL CALIBRATION"
END_MARKER = "# END EMPIRICAL CALIBRATION"
DEFAULT_TRAIN_CSV = os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_train.csv")
DEFAULT_CALIBRATION_JSON = os.path.join(PROJECT_ROOT, "data", "generator_profiler_calibration_v2.json")
PROFILER_PATHS = (
    os.path.join(PROJECT_ROOT, "models", "generator_profiler.py"),
    os.path.join(PROJECT_ROOT, "hf_space", "models", "generator_profiler.py"),
)


def validate_calibration_input_path(path: str) -> str:
    """Enforces split isolation: calibration may only read train CSV, never test or cross-domain splits."""
    norm = os.path.normpath(os.path.abspath(path)).lower()
    base = os.path.basename(norm)
    forbidden_tokens = ("test", "cross_domain")
    if any(tok in base for tok in forbidden_tokens) or "kazai_bench_v2_test" in norm or "cross_domain" in norm:
        raise ValueError(f"Leakage guard blocked non-training dataset path: {path}")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Training dataset not found: {path}")
    return path


def _mahalanobis_min_distance(
    x: np.ndarray,
    families: Sequence[str],
    means: Dict[str, np.ndarray],
    stds: np.ndarray,
    inv_cov: np.ndarray,
) -> Tuple[str, float]:
    dim = x.shape[0]
    best_fam = families[0]
    best_dist = float("inf")
    for fam in families:
        z = (x - means[fam]) / stds
        dist = math.sqrt(max(0.0, float(z @ inv_cov @ z) / float(dim)))
        if dist < best_dist:
            best_dist = dist
            best_fam = fam
    return best_fam, best_dist


def _fit_subset_numpy(
    vectors_by_fam: Dict[str, np.ndarray],
    families: Sequence[str],
    shrinkage: float = 0.20,
    ridge: float = 1e-3,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    stacked = np.vstack([vectors_by_fam[f] for f in families])
    stds = np.maximum(stacked.std(axis=0, ddof=1), 1e-4)
    means = {f: vectors_by_fam[f].mean(axis=0) for f in families}
    centered_z = np.vstack([(vectors_by_fam[f] - means[f]) / stds for f in families])
    dim = centered_z.shape[1]
    denom = max(1, centered_z.shape[0] - len(families))
    pooled_cov = (centered_z.T @ centered_z) / float(denom)
    reg_cov = (1.0 - shrinkage) * pooled_cov + shrinkage * np.diag(np.diag(pooled_cov)) + ridge * np.eye(dim)
    inv_cov = np.linalg.inv(reg_cov)
    return means, stds, inv_cov


def _format_empirical_constants_block(class_stats: Dict[str, Dict[str, Any]]) -> str:
    lines = [
        BEGIN_MARKER,
        "EMPIRICAL_CLASS_STATS: Dict[str, Dict[str, Any]] = {",
    ]
    for fam in EMPIRICAL_GENERATOR_FAMILIES:
        entry = class_stats[fam]
        lines.append(f"    {fam!r}: {{")
        lines.append(f"        'count': {int(entry['count'])},")
        mean_str = ", ".join(f"{float(v):.6f}" for v in entry["mean"])
        lines.append(f"        'mean': ({mean_str}),")
        lines.append("        'cov': (")
        for row in entry["cov"]:
            row_str = ", ".join(f"{float(v):.6f}" for v in row)
            lines.append(f"            ({row_str}),")
        lines.append("        ),")
        lines.append("    },")
    lines.append("}")
    lines.append(END_MARKER)
    return "\n".join(lines)


def _update_profiler_files(block: str) -> None:
    pattern = re.compile(
        re.escape(BEGIN_MARKER) + r".*?" + re.escape(END_MARKER),
        flags=re.DOTALL,
    )
    for path in PROFILER_PATHS:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        if not pattern.search(content):
            raise RuntimeError(f"Calibration markers not found in {path}")
        updated = pattern.sub(block, content, count=1)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(updated)


def _verify_zero_drift(computed_stats: Dict[str, Dict[str, Any]], tol: float = 1e-4) -> bool:
    if set(EMPIRICAL_CLASS_STATS.keys()) != set(EMPIRICAL_GENERATOR_FAMILIES):
        return False
    for fam in EMPIRICAL_GENERATOR_FAMILIES:
        c_entry = computed_stats[fam]
        s_entry = EMPIRICAL_CLASS_STATS[fam]
        if int(c_entry["count"]) != int(s_entry["count"]):
            return False
        for a, b in zip(c_entry["mean"], s_entry["mean"]):
            if abs(float(a) - float(b)) > tol:
                return False
        for row_a, row_b in zip(c_entry["cov"], s_entry["cov"]):
            for a, b in zip(row_a, row_b):
                if abs(float(a) - float(b)) > tol:
                    return False
    # Verify HF Space byte-identical mirror parity as well
    with open(PROFILER_PATHS[0], "rb") as f_main, open(PROFILER_PATHS[1], "rb") as f_hf:
        if f_main.read() != f_hf.read():
            return False
    # Also confirm pure-Python inversion succeeds cleanly for full set
    stds_py, reg_py = _compute_pooled_subset_moments(EMPIRICAL_GENERATOR_FAMILIES, EMPIRICAL_CLASS_STATS)
    inv_py = _invert_matrix_pure_python(reg_py)
    return len(stds_py) == len(EMPIRICAL_FEATURE_NAMES) and len(inv_py) == len(EMPIRICAL_FEATURE_NAMES)


def run_train_calibration(
    train_csv_path: str = DEFAULT_TRAIN_CSV,
    output_json: Optional[str] = DEFAULT_CALIBRATION_JSON,
    apply_to_profiler: bool = False,
    check_only: bool = False,
    print_python: bool = False,
    shrinkage: float = 0.20,
    ridge: float = 1e-3,
    seed: int = 42,
) -> Dict[str, Any]:
    validated_path = validate_calibration_input_path(train_csv_path)
    base_profiler = MultiModelGeneratorProfiler(profile_mode="phase2_archetypes")

    vectors_list: Dict[str, List[List[float]]] = defaultdict(list)
    domains_list: Dict[str, List[str]] = defaultdict(list)
    with open(validated_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gen = str(row.get("generator", ""))
            if gen not in EMPIRICAL_GENERATOR_FAMILIES:
                continue
            feats = base_profiler.extract_empirical_profile(row["text"])
            vectors_list[gen].append([float(feats[k]) for k in EMPIRICAL_FEATURE_NAMES])
            domains_list[gen].append(str(row.get("domain", "")))

    vectors_np: Dict[str, np.ndarray] = {
        fam: np.asarray(vectors_list[fam], dtype=float)
        for fam in EMPIRICAL_GENERATOR_FAMILIES
    }

    class_stats: Dict[str, Dict[str, Any]] = {}
    for fam in EMPIRICAL_GENERATOR_FAMILIES:
        arr = vectors_np[fam]
        mu = arr.mean(axis=0)
        cov = np.cov(arr, rowvar=False, ddof=1)
        class_stats[fam] = {
            "count": int(arr.shape[0]),
            "mean": [round(float(v), 6) for v in mu],
            "cov": [[round(float(v), 6) for v in row] for row in cov],
        }

    # 5-fold stratified closed-set CV strictly on train AI rows
    rng = np.random.default_rng(seed)
    folds = {
        fam: np.array_split(rng.permutation(vectors_np[fam].shape[0]), 5)
        for fam in EMPIRICAL_GENERATOR_FAMILIES
    }
    cv_correct = 0
    cv_total = 0
    news_correct = 0
    news_total = 0
    per_gen_hits: Dict[str, List[int]] = {f: [0, 0] for f in EMPIRICAL_GENERATOR_FAMILIES}
    for f_idx in range(5):
        tr_sub = {
            fam: vectors_np[fam][np.concatenate([folds[fam][k] for k in range(5) if k != f_idx])]
            for fam in EMPIRICAL_GENERATOR_FAMILIES
        }
        means, stds, inv_cov = _fit_subset_numpy(tr_sub, EMPIRICAL_GENERATOR_FAMILIES, shrinkage=shrinkage, ridge=ridge)
        for fam in EMPIRICAL_GENERATOR_FAMILIES:
            for row_idx in folds[fam][f_idx]:
                pred_fam, _ = _mahalanobis_min_distance(
                    vectors_np[fam][int(row_idx)], EMPIRICAL_GENERATOR_FAMILIES, means, stds, inv_cov
                )
                cv_total += 1
                per_gen_hits[fam][1] += 1
                if pred_fam == fam:
                    cv_correct += 1
                    per_gen_hits[fam][0] += 1
                if domains_list[fam][int(row_idx)] == "news":
                    news_total += 1
                    if pred_fam == fam:
                        news_correct += 1

    # 3-fold LOGO unseen OOD audit at empirical threshold
    tau_emp = float(DEFAULT_OOD_THRESHOLDS["kazai_v2_empirical"])
    logo_audit: Dict[str, Dict[str, float]] = {}
    for held_out in EMPIRICAL_GENERATOR_FAMILIES:
        seen = [f for f in EMPIRICAL_GENERATOR_FAMILIES if f != held_out]
        seen_sub = {f: vectors_np[f] for f in seen}
        means_s, stds_s, inv_s = _fit_subset_numpy(seen_sub, seen, shrinkage=shrinkage, ridge=ridge)
        ho_dists = [
            _mahalanobis_min_distance(x, seen, means_s, stds_s, inv_s)[1]
            for x in vectors_np[held_out]
        ]
        id_dists = [
            _mahalanobis_min_distance(x, seen, means_s, stds_s, inv_s)[1]
            for f in seen
            for x in seen_sub[f]
        ]
        logo_audit[held_out] = {
            "unseen_ood_recall_at_tau": round(sum(1 for d in ho_dists if d > tau_emp) / float(len(ho_dists)), 4),
            "seen_id_retention_at_tau": round(sum(1 for d in id_dists if d <= tau_emp) / float(len(id_dists)), 4),
            "unseen_median_dist": round(float(np.median(ho_dists)), 4),
            "seen_p85_dist": round(float(np.percentile(id_dists, 85)), 4),
        }

    means_all, stds_all, inv_all = _fit_subset_numpy(vectors_np, EMPIRICAL_GENERATOR_FAMILIES, shrinkage=shrinkage, ridge=ridge)
    full_id_dists = [
        _mahalanobis_min_distance(x, EMPIRICAL_GENERATOR_FAMILIES, means_all, stds_all, inv_all)[1]
        for fam in EMPIRICAL_GENERATOR_FAMILIES
        for x in vectors_np[fam]
    ]

    block = _format_empirical_constants_block(class_stats)
    if apply_to_profiler:
        _update_profiler_files(block)
    if print_python:
        print(block)

    drift_ok = _verify_zero_drift(class_stats) if check_only else True
    payload = {
        "source_dataset": os.path.relpath(validated_path, PROJECT_ROOT).replace("\\", "/"),
        "leakage_verified": True,
        "train_ai_rows": sum(int(class_stats[f]["count"]) for f in EMPIRICAL_GENERATOR_FAMILIES),
        "feature_dimensions": len(EMPIRICAL_FEATURE_NAMES),
        "feature_names": list(EMPIRICAL_FEATURE_NAMES),
        "empirical_families": list(EMPIRICAL_GENERATOR_FAMILIES),
        "calibrated_ood_threshold": tau_emp,
        "full_train_id_distance_quantiles": {
            "p50": round(float(np.percentile(full_id_dists, 50)), 4),
            "p85": round(float(np.percentile(full_id_dists, 85)), 4),
            "p90": round(float(np.percentile(full_id_dists, 90)), 4),
            "p95": round(float(np.percentile(full_id_dists, 95)), 4),
        },
        "cv5_closed_set_accuracy": round(cv_correct / float(max(1, cv_total)), 4),
        "cv5_within_news_accuracy": round(news_correct / float(max(1, news_total)), 4),
        "cv5_per_generator_recall": {
            fam: round(v[0] / float(max(1, v[1])), 4) for fam, v in per_gen_hits.items()
        },
        "train_logo_ood_audit": logo_audit,
        "drift_check_passed": drift_ok,
    }
    if output_json:
        os.makedirs(os.path.dirname(os.path.abspath(output_json)), exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate empirical generator profiler on KazAI-Bench v2 train split only.")
    parser.add_argument("--train-csv", default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--output-json", "--write-json", dest="output_json", default=DEFAULT_CALIBRATION_JSON)
    parser.add_argument("--no-json", action="store_true", help="Skip writing calibration JSON artifact.")
    parser.add_argument("--write", action="store_true", help="Write calibrated constants into models/generator_profiler.py and hf_space mirror.")
    parser.add_argument("--print-python", action="store_true", help="Print formatted EMPIRICAL_CLASS_STATS block to stdout.")
    parser.add_argument("--check", action="store_true", help="Verify committed constants match train.csv without drift.")
    args = parser.parse_args()

    out_json = None if args.no_json else args.output_json
    res = run_train_calibration(
        train_csv_path=args.train_csv,
        output_json=out_json,
        apply_to_profiler=bool(args.write),
        check_only=bool(args.check),
        print_python=bool(args.print_python),
    )
    if not args.print_python:
        print(json.dumps(res, indent=2))
    if args.check and not res["drift_check_passed"]:
        raise SystemExit("ERROR: EMPIRICAL_CLASS_STATS in models/generator_profiler.py or hf_space mirror drifted from train calibration.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run `--write`, `--check`, and unit tests**

Run:
```powershell
C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe scripts/calibrate_generator_profiler.py --write
C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe scripts/calibrate_generator_profiler.py --check
C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_calibrate_generator_profiler.py tests/test_generator_profiler.py tests/test_hf_space_bundle.py -v
```
Expected: `--check` exits `0` with `drift_check_passed: true`, `cv5_closed_set_accuracy >= 0.80`, and all tests PASS (including byte-parity check in `test_hf_space_bundle.py`).

- [ ] **Step 5: Commit Task 2**

```powershell
git add scripts/calibrate_generator_profiler.py data/generator_profiler_calibration_v2.json models/generator_profiler.py hf_space/models/generator_profiler.py tests/test_calibrate_generator_profiler.py tests/test_generator_profiler.py
git commit -m "feat(calibration): add leakage-guarded train calibrator and activate 25D empirical Mahalanobis mode"
```

---

### Task 3: Extend Phase 4 Evaluator (`scripts/evaluate_cross_domain_robustness.py`), Regenerate Artifacts & Full Regression Verification

**Files:**
- Modify: `scripts/evaluate_cross_domain_robustness.py:1-479`
- Modify: `tests/test_evaluate_cross_domain.py:1-123`
- Modify: `tests/test_subproject4_phase4_stats.py:1-255`
- Regenerate: `data/cross_domain_evaluation_v2.json`, `docs/reports/2026-11-13-phase4-cross-domain-v2-report.md`, `data/multi_generator_logo_results.json`, `data/chart_multi_generator_fingerprints_and_logo.png`

**Interfaces:**
- Consumes from Tasks 1 & 2: `MultiModelGeneratorProfiler(profile_mode="kazai_v2_empirical")`, `EMPIRICAL_GENERATOR_FAMILIES`, calibrated default `MultiModelGeneratorProfiler()` (`phase2_archetypes`, `tau=1.40`).
- Produces:
  - `evaluate_empirical_profiler_suite(eval_items: Sequence[Dict[str, Any]], threshold: float) -> Dict[str, Any]`
  - `results["empirical_attribution_benchmark"]` with keys: `families`, `total_ai_evaluated`, `stage1_flagged_ai_count`, `closed_set_accuracy_ai_all`, `balanced_recall_ai_all`, `closed_set_accuracy_stage1_flagged`, `per_generator_attribution`, `logo_unseen_detection`, `logo_mean_raw_ood_recall`, `logo_mean_stage1_gated_ood_recall`.

- [ ] **Step 1: Write failing tests in `tests/test_evaluate_cross_domain.py` and `tests/test_subproject4_phase4_stats.py`**

In `tests/test_evaluate_cross_domain.py`:
1. Inside `test_dry_run_execution_creates_json_and_report`:
```python
            self.assertIn("empirical_attribution_benchmark", res)
            emp = res["empirical_attribution_benchmark"]
            self.assertIn("closed_set_accuracy_ai_all", emp)
            self.assertIn("logo_unseen_detection", emp)
```
2. Inside `test_full_benchmark_meets_phase4_acceptance_criteria`:
```python
        # Calibrated Phase 2 OOD boundary must robustly reject non-calque unseen Kazakh LLMs
        self.assertIsNotNone(results["aggregate"]["unseen_ood_recall"])
        self.assertGreater(results["aggregate"]["unseen_ood_recall"], 0.50)

        self.assertIn("empirical_attribution_benchmark", results)
        emp = results["empirical_attribution_benchmark"]
        self.assertEqual(emp["total_ai_evaluated"], 250)
        self.assertGreaterEqual(emp["closed_set_accuracy_ai_all"], 0.65)
        self.assertGreater(emp["logo_mean_raw_ood_recall"], 0.25)
```

In `tests/test_subproject4_phase4_stats.py` inside `test_phase4_cross_domain_runs_active_onnx_on_kazai_bench_v2`:
```python
    assert "empirical_attribution_benchmark" in res
    assert "logo_unseen_detection" in res["empirical_attribution_benchmark"]
```

- [ ] **Step 2: Run tests to verify failure**

Run:
```powershell
C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_evaluate_cross_domain.py tests/test_subproject4_phase4_stats.py -v
```
Expected: FAIL (`AssertionError: 'empirical_attribution_benchmark' not found` and `unseen_ood_recall` check if run before script update).

- [ ] **Step 3: Implement `evaluate_empirical_profiler_suite` and Section 6 Markdown rendering in `scripts/evaluate_cross_domain_robustness.py`**

1. Update the profiler import at the top of `scripts/evaluate_cross_domain_robustness.py` (line 40):
```python
from models.generator_profiler import (
    EMPIRICAL_GENERATOR_FAMILIES,
    KNOWN_GENERATOR_FAMILIES,
    MultiModelGeneratorProfiler,
)
```
2. Inside `evaluate_cross_domain_benchmark` (`lines 162-171`), preserve `"text": rec["text"]` inside `item` so `all_items` carries raw text strictly in memory without persisting it to `cross_domain_evaluation_v2.json` (`unseen_generator_breakdown` does not serialize `all_items`).
3. Add `evaluate_empirical_profiler_suite`:
```python
def evaluate_empirical_profiler_suite(
    eval_items: Sequence[Dict[str, Any]],
    threshold: float,
) -> Dict[str, Any]:
    """
    Evaluates the 25-D train-calibrated KazAI-Bench v2 empirical profiler in both:
    1. Closed-set 3-generator attribution (all AI samples and Stage-1 flagged subset)
    2. 3-fold Leave-One-Generator-Out (LOGO) unseen OOD detection
    """
    emp_full = MultiModelGeneratorProfiler(profile_mode="kazai_v2_empirical")
    ai_items = [
        it for it in eval_items
        if int(it.get("label", 0)) == 1 and it.get("generator") in EMPIRICAL_GENERATOR_FAMILIES
    ]

    per_gen_counts: Dict[str, Dict[str, Any]] = {}
    all_hits = 0
    flagged_hits = 0
    flagged_total = 0
    per_gen_recalls: List[float] = []

    for fam in EMPIRICAL_GENERATOR_FAMILIES:
        fam_items = [it for it in ai_items if it["generator"] == fam]
        n_fam = len(fam_items)
        hits_fam = 0
        flagged_fam = 0
        flagged_hits_fam = 0
        confused_counts: Dict[str, int] = {}
        for it in fam_items:
            res_raw = emp_full.profile_document(
                it["text"], ai_probability=1.0, verdict="Machine-Generated"
            )
            confused_counts[res_raw.predicted_family] = confused_counts.get(res_raw.predicted_family, 0) + 1
            if res_raw.predicted_family == fam and not res_raw.is_unseen_generator:
                hits_fam += 1
                all_hits += 1
            if float(it["score"]) >= threshold:
                flagged_fam += 1
                flagged_total += 1
                res_gated = emp_full.profile_document(
                    it["text"],
                    ai_probability=float(it["score"]),
                    verdict="Machine-Generated",
                    human_threshold=threshold,
                )
                if res_gated.predicted_family == fam and not res_gated.is_unseen_generator:
                    flagged_hits_fam += 1
                    flagged_hits += 1
        rec_raw = (hits_fam / float(n_fam)) if n_fam > 0 else None
        if rec_raw is not None:
            per_gen_recalls.append(rec_raw)
        per_gen_counts[fam] = {
            "count": n_fam,
            "raw_attribution_recall": round(rec_raw, 4) if rec_raw is not None else None,
            "stage1_flagged_count": flagged_fam,
            "stage1_flagged_attribution_recall": round(flagged_hits_fam / float(flagged_fam), 4) if flagged_fam > 0 else None,
            "predicted_family_counts_raw": dict(sorted(confused_counts.items())),
        }

    # 3-fold LOGO unseen OOD detection across real generators
    logo_results: Dict[str, Dict[str, Any]] = {}
    raw_ood_rates: List[float] = []
    gated_ood_rates: List[float] = []
    for held_out in EMPIRICAL_GENERATOR_FAMILIES:
        seen = [f for f in EMPIRICAL_GENERATOR_FAMILIES if f != held_out]
        logo_prof = MultiModelGeneratorProfiler(
            profile_mode="kazai_v2_empirical",
            active_families=seen,
        )
        ho_items = [it for it in ai_items if it["generator"] == held_out]
        id_items = [it for it in ai_items if it["generator"] in seen]

        raw_hits = 0
        gated_hits = 0
        for it in ho_items:
            p_raw = logo_prof.profile_document(it["text"], ai_probability=1.0, verdict="Machine-Generated")
            if p_raw.is_unseen_generator:
                raw_hits += 1
            is_s1 = float(it["score"]) >= threshold
            p_gated = logo_prof.profile_document(
                it["text"],
                ai_probability=float(it["score"]),
                verdict="Machine-Generated" if is_s1 else "Authentic Human",
                human_threshold=threshold,
            )
            if p_gated.is_unseen_generator:
                gated_hits += 1

        id_retained = sum(
            1
            for it in id_items
            if not logo_prof.profile_document(it["text"], ai_probability=1.0, verdict="Machine-Generated").is_unseen_generator
        )
        n_ho = len(ho_items)
        r_raw = (raw_hits / float(n_ho)) if n_ho > 0 else None
        r_gated = (gated_hits / float(n_ho)) if n_ho > 0 else None
        if r_raw is not None:
            raw_ood_rates.append(r_raw)
        if r_gated is not None:
            gated_ood_rates.append(r_gated)

        logo_results[held_out] = {
            "held_out_count": n_ho,
            "seen_families": seen,
            "raw_unseen_ood_recall": round(r_raw, 4) if r_raw is not None else None,
            "stage1_gated_ood_recall": round(r_gated, 4) if r_gated is not None else None,
            "seen_id_retention_rate": round(id_retained / float(len(id_items)), 4) if id_items else None,
        }

    total_ai = len(ai_items)
    return {
        "profile_mode": "kazai_v2_empirical",
        "ood_threshold": emp_full.ood_threshold,
        "families": list(EMPIRICAL_GENERATOR_FAMILIES),
        "total_ai_evaluated": total_ai,
        "stage1_flagged_ai_count": flagged_total,
        "closed_set_accuracy_ai_all": round(all_hits / float(total_ai), 4) if total_ai > 0 else None,
        "balanced_recall_ai_all": round(sum(per_gen_recalls) / float(len(per_gen_recalls)), 4) if per_gen_recalls else None,
        "closed_set_accuracy_stage1_flagged": round(flagged_hits / float(flagged_total), 4) if flagged_total > 0 else None,
        "per_generator_attribution": per_gen_counts,
        "logo_unseen_detection": logo_results,
        "logo_mean_raw_ood_recall": round(sum(raw_ood_rates) / float(len(raw_ood_rates)), 4) if raw_ood_rates else None,
        "logo_mean_stage1_gated_ood_recall": round(sum(gated_ood_rates) / float(len(gated_ood_rates)), 4) if gated_ood_rates else None,
    }
```
4. Attach `"empirical_attribution_benchmark": evaluate_empirical_profiler_suite(all_items, threshold)` to the dictionary returned at the bottom of `evaluate_cross_domain_benchmark` (`line 278`).
5. Inside `render_cross_domain_markdown_report(results: Dict[str, Any]) -> str`, immediately before `return "\n".join(lines)` (`line 425`), append Section 6 with zero decorative emojis:
```python
    emp = results.get("empirical_attribution_benchmark") or {}
    if emp:
        lines.extend(
            [
                "",
                "---",
                "",
                "## 6. Empirical KazAI-Bench v2 Attribution & 3-Fold LOGO Unseen Detection",
                "",
                f"- **Profiler Mode:** `{emp.get('profile_mode', 'kazai_v2_empirical')}` (`tau_ood = {float(emp.get('ood_threshold', 1.08)):.2f}`)",
                f"- **Closed-Set 3-Generator Attribution Accuracy (All AI, N={emp.get('total_ai_evaluated', 0)}):** `{_fmt_pct(emp.get('closed_set_accuracy_ai_all'))}` (Balanced Recall: `{_fmt_pct(emp.get('balanced_recall_ai_all'))}`)",
                f"- **Closed-Set Accuracy (Stage-1 Flagged AI, N={emp.get('stage1_flagged_ai_count', 0)}):** `{_fmt_pct(emp.get('closed_set_accuracy_stage1_flagged'))}`",
                f"- **Mean 3-Fold LOGO Unseen OOD Recall:** `{_fmt_pct(emp.get('logo_mean_raw_ood_recall'))}` (Stage-1 Gated: `{_fmt_pct(emp.get('logo_mean_stage1_gated_ood_recall'))}`)",
                "",
                "### 6.1 Closed-Set Generator Attribution (Cross-Domain Test)",
                "",
                "| Generator Family | N (AI) | Raw Attribution Recall | Stage-1 Flagged (N) | Stage-1 Flagged Attribution Recall |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        per_gen_emp = emp.get("per_generator_attribution", {})
        for fam in EMPIRICAL_GENERATOR_FAMILIES:
            st = per_gen_emp.get(fam, {})
            lines.append(
                f"| `{fam}` | {st.get('count', 0)} | {_fmt_pct(st.get('raw_attribution_recall'))} | "
                f"{st.get('stage1_flagged_count', 0)} | {_fmt_pct(st.get('stage1_flagged_attribution_recall'))} |"
            )

        lines.extend(
            [
                "",
                "### 6.2 3-Fold Leave-One-Generator-Out (LOGO) Unseen OOD Detection",
                "",
                "| Held-Out Unseen Generator | N | Raw Unseen OOD Recall | Stage-1 Gated OOD Recall | Seen-Family ID Retention |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        logo_map = emp.get("logo_unseen_detection", {})
        for fam in EMPIRICAL_GENERATOR_FAMILIES:
            lg = logo_map.get(fam, {})
            lines.append(
                f"| `{fam}` | {lg.get('held_out_count', 0)} | {_fmt_pct(lg.get('raw_unseen_ood_recall'))} | "
                f"{_fmt_pct(lg.get('stage1_gated_ood_recall'))} | {_fmt_pct(lg.get('seen_id_retention_rate'))} |"
            )
```

- [ ] **Step 4: Run evaluators & full regression verification suites**

Run:
```powershell
C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe scripts/evaluate_multi_generator_profiler.py
C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe scripts/evaluate_cross_domain_robustness.py
C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_generator_profiler.py tests/test_calibrate_generator_profiler.py tests/test_evaluate_multi_generator_profiler.py tests/test_evaluate_cross_domain.py tests/test_subproject4_phase4_stats.py tests/test_hf_space_bundle.py tests/test_pattern_prober.py tests/test_unseen_detector_integration.py tests/test_ui_integration.py tests/test_api_v1_analyze_and_lexicon.py -v
```
Expected: ALL tests PASS (zero failures, zero skipped/relaxed checks), `unseen_ood_recall > 0.50` in `data/cross_domain_evaluation_v2.json`, and populated `empirical_attribution_benchmark` metrics reported honestly in JSON and `docs/reports/2026-11-13-phase4-cross-domain-v2-report.md`.

- [ ] **Step 5: Commit Task 3**

```powershell
git add scripts/evaluate_cross_domain_robustness.py tests/test_evaluate_cross_domain.py tests/test_subproject4_phase4_stats.py data/cross_domain_evaluation_v2.json data/multi_generator_logo_results.json data/chart_multi_generator_fingerprints_and_logo.png
git add -f docs/reports/2026-11-13-phase4-cross-domain-v2-report.md
git commit -m "feat(eval): add empirical 25D attribution and 3-fold LOGO evaluation to Phase 4 robustness benchmark"
```
