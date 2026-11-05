# Track 1: Automated Continuous Learning Loop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Wire harvested and verified Kazakh Threads comments (`data/threads_staged/*.json`) into an automated continuous learning loop featuring a persistent cross-run candidate buffer (`data/sentinel_buffer.json`), morphophonological root promotion into `data/discovered_lexicon.json`, automatic FST lexicon hot-reloading across `DynamicFSTOverlay`, `OfflineHeuristicDetector`, and `ONNXDualStreamDetector`, shadow benchmark regression guarding against the 500-document Phase 4 benchmark (`data/cross_domain_benchmark.json`), and automated Before-vs-After evaluation reporting (`models/continuous_evaluator.py` and `scripts/run_continuous_learning.py`).

**Architecture:** Task 1 upgrades `src/auto_fst/overlay.py` (`DynamicFSTOverlay`) and `src/auto_fst/guard.py` (`RegressionGuard`) to automatically load `data/discovered_lexicon.json` upon initialization, expose `.reload_discovered_lexicon()`, and write lexicon updates atomically via `tempfile.mkstemp` + `os.replace`. Task 2 upgrades `models/fst_sentinel.py` (`AutoFSTSentinel`) with persistent buffer serialization (`data/sentinel_buffer.json`, converting `posts: set` and `affixes: set` to sorted JSON lists and back with corrupted-JSON resilience), high-confidence morphophonological promotion criteria (`passes_morphophonological_promotion`), and staged batch replay (`replay_staged_batches`). Task 3 wires dynamic lexicon synchronization and `.reload_lexicon()` into `models/heuristic_detector.py` (`OfflineHeuristicDetector`) and `models/document_detector.py` (`ONNXDualStreamDetector`) with `hf_space/` parity. Task 4 builds `models/continuous_evaluator.py` (`ContinuousLearningEvaluator`) to compute Before-vs-After OOV reduction, newly segmented tokens, human FPR at $\tau = 0.9980$, dynamic gate shift ($\Delta g$), and shadow benchmark regression quarantine on `data/cross_domain_benchmark.json`. Task 5 builds the unified CLI runner `scripts/run_continuous_learning.py` and executes the end-to-end verification suite.

**Tech Stack:** Python 3.12 (`pytest`, `unittest`, `dataclasses`, `json`, `tempfile`, `os`, `glob`, `re`, `argparse`), `src.auto_fst.overlay` (`DynamicFSTOverlay`), `models.fst_sentinel` (`AutoFSTSentinel`), `models.heuristic_detector` (`OfflineHeuristicDetector`), `models.document_detector` (`ONNXDualStreamDetector`), `models.domain_calibrator` (`DomainCalibrator`).

## Global Constraints

- **Python Interpreter & Encoding:** Always execute Python and `pytest` from `c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection` in Windows PowerShell using:
  ```powershell
  Set-Location "c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection"; $env:PYTHONIOENCODING="utf-8"; C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest ...
  ```
- **Zero Decorative Emojis:** Strictly zero decorative Unicode emojis or dingbat symbols in any code, docstring, test, JSON output, Markdown report, or commit message (verified by regex `[\U00010000-\U0010ffff\u2600-\u26ff\u2700-\u27bf\ufe0f]`). Note: Raw harvested user comments in `data/threads_staged/*.json` may contain user-typed emojis; evaluation reports and code must not emit emojis.
- **Atomic File Writes:** All JSON and Markdown file persistence (`data/sentinel_buffer.json`, `data/discovered_lexicon.json`, `data/sentinel_audit.json`, `data/continuous_learning_eval.json`, and `docs/reports/2026-11-05-continuous-learning-evaluation-report.md`) MUST use `tempfile.mkstemp` in the target directory followed by `os.replace` and a `finally` cleanup block.
- **Set Serialization Contract:** Candidate buffer sets (`posts: Set[str]`, `affixes: Set[str]`) MUST be serialized to JSON as `sorted(list(...))` and deserialized back to `set(...)` upon loading. Missing, empty, or corrupted `data/sentinel_buffer.json` files must be handled gracefully by initializing an empty buffer `{}` without raising unhandled exceptions.
- **Backward Compatibility & Dual-Tree `hf_space/` Parity:**
  - Preserve global calibrated threshold $\tau = 0.9980$, aggregate ROC-AUC = `1.0000`, and `FPR@95%TPR` = `0.0000` on `data/cross_domain_benchmark.json`.
  - Synchronize modified shared files (`src/auto_fst/overlay.py` -> `hf_space/auto_fst/overlay.py`, `src/auto_fst/guard.py` -> `hf_space/auto_fst/guard.py`, `models/heuristic_detector.py` -> `hf_space/models/heuristic_detector.py`, `models/document_detector.py` -> `hf_space/models/document_detector.py`) byte-for-byte.
- **Gitignore Handling for `docs/`:** Because `docs` is in `.gitignore`, always use `git add -f` when staging files inside `docs/`.

---

## 1. User Review Gate / Prerequisites & File Map

### Target Files to Create or Modify

| File Path | Action | Responsibility |
| :--- | :--- | :--- |
| `src/auto_fst/overlay.py` | Modify | Auto-load `data/discovered_lexicon.json` in `DynamicFSTOverlay.__init__`, add `.reload_discovered_lexicon()`, atomic `save_to_json()`, and corrupted-JSON resilience in `load_from_json()`. |
| `src/auto_fst/guard.py` | Modify | Use isolated baseline overlay (`auto_load_discovered=False`) in `RegressionGuard` and add `"қазақстан"`, `"казакстан"`, `"продук"`, `"продукт"`, `"продукты"` to `RESERVED_NATIVE_ROOTS` to prevent false boundary peeling. |
| `models/fst_sentinel.py` | Modify | Add persistent buffer (`data/sentinel_buffer.json`) with `load_buffer()` / `save_buffer()`, `passes_morphophonological_promotion()`, and `replay_staged_batches()`. |
| `models/heuristic_detector.py` | Modify | Add `_sync_loanword_set()` and `.reload_lexicon()` to `OfflineHeuristicDetector` so newly promoted FST roots immediately update `self.loanword_set` and the dynamic gate $g$ without restart. |
| `models/document_detector.py` | Modify | Add `.reload_lexicon()` to `ONNXDualStreamDetector` to hot-reload `fallback_detector`, `morpheme_tokenizer.fst`, and `profiler.fst`. |
| `models/continuous_evaluator.py` | Create | Implement `ContinuousLearningEvaluator`, `SocialAdaptationMetrics`, `ShadowBenchmarkMetrics`, and `ContinuousEvaluationReport` for Before-vs-After social evaluation and 500-doc benchmark regression quarantine. |
| `scripts/run_continuous_learning.py` | Create | Unified CLI and programmatic pipeline executing staged batch replay, persistent buffer & lexicon update, shadow benchmark verification, and report generation. |
| `tests/test_continuous_learning_loop.py` | Create | TDD unit and integration test suite covering buffer serialization, corrupted JSON recovery, morphophonological promotion, dynamic gate adaptation, regression quarantine, and CLI execution. |
| `data/sentinel_buffer.json` | Create (Generated) | Persistent cross-run candidate root buffer with sorted `posts` and `affixes` lists. |
| `data/discovered_lexicon.json` | Modify (Generated) | Updated FST discovered root lexicon containing promoted stems from `data/threads_staged/*.json`. |
| `data/continuous_learning_eval.json` | Create (Generated) | Structured Before-vs-After evaluation and shadow benchmark audit JSON artifact. |
| `docs/reports/2026-11-05-continuous-learning-evaluation-report.md` | Create (Generated) | Publication-ready Markdown and LaTeX evaluation report. |

---

## 2. Detailed Step-by-Step TDD Tasks

### Task 1: Auto-Loading & Hot-Reloading Discovered Lexicon in `DynamicFSTOverlay` (`src/auto_fst/overlay.py` & `src/auto_fst/guard.py`)

**Files:**
- Modify: `src/auto_fst/overlay.py:1-145,425-445`
- Modify: `src/auto_fst/guard.py:21-74`
- Test: `tests/test_continuous_learning_loop.py`

**Interfaces:**
- Consumes: `data/discovered_lexicon.json`
- Produces:
  - `DynamicFSTOverlay.__init__(self, normalizer: Optional[RussianLayoutNormalizer] = None, lexicon_path: Optional[str] = None, auto_load_discovered: bool = True)`
  - `DynamicFSTOverlay.reload_discovered_lexicon(self, path: Optional[str] = None) -> int`
  - `DynamicFSTOverlay.save_to_json(self, path: Optional[str] = None) -> None` (atomic via `tempfile.mkstemp` + `os.replace`)
  - `DynamicFSTOverlay.load_from_json(self, path: Optional[str] = None) -> int` (graceful handling of missing/corrupted JSON)

- [ ] **Step 1: Write the failing test in `tests/test_continuous_learning_loop.py`**

Create `tests/test_continuous_learning_loop.py`:

```python
# -*- coding: utf-8 -*-
"""
tests/test_continuous_learning_loop.py: Comprehensive unit and integration test suite
for Track 1 Automated Continuous Learning Loop (Persistent Sentinel Buffer,
DynamicFSTOverlay Auto-Loading/Hot-Reload, Dynamic Gate Adaptation, Shadow Benchmark
Quarantine, and Before-vs-After Continuous Learning Evaluation).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import unittest

from src.auto_fst.overlay import DynamicFSTOverlay
from src.auto_fst.guard import RegressionGuard


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u26ff\u2700-\u27bf\ufe0f]")


class TestTask1OverlayAutoLoadAndHotReload(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.lexicon_path = os.path.join(self.tmpdir.name, "discovered_lexicon.json")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_overlay_auto_loads_discovered_lexicon_on_init(self):
        payload = {
            "version": "1.0.0",
            "roots": {
                "мазақ": {
                    "harmony": "hard",
                    "coda": "voiceless",
                    "origin": "threads_sentinel",
                }
            },
        }
        with open(self.lexicon_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        overlay = DynamicFSTOverlay(lexicon_path=self.lexicon_path, auto_load_discovered=True)
        self.assertIn("мазақ", overlay.custom_lexicon)
        self.assertIn("мазақ", overlay.loanword_roots)
        segmented = overlay.analyze_and_segment("Олар бізді мазақтап күлді")
        self.assertIn("мазақ -та -п", segmented)

    def test_overlay_hot_reload_and_corrupted_json_resilience(self):
        overlay = DynamicFSTOverlay(lexicon_path=self.lexicon_path, auto_load_discovered=False)
        self.assertNotIn("официант", overlay.custom_lexicon)

        # Write corrupted JSON first -> should return 0 and not crash
        with open(self.lexicon_path, "w", encoding="utf-8") as f:
            f.write("{corrupted_json: [1, 2")
        loaded_corrupt = overlay.reload_discovered_lexicon()
        self.assertEqual(loaded_corrupt, 0)

        # Write valid lexicon and hot-reload
        writer_overlay = DynamicFSTOverlay(lexicon_path=self.lexicon_path, auto_load_discovered=False)
        writer_overlay.register_root("официант", {"harmony": "hard", "coda": "voiceless"})
        writer_overlay.save_to_json(self.lexicon_path)

        loaded_valid = overlay.reload_discovered_lexicon()
        self.assertEqual(loaded_valid, 1)
        self.assertIn("официант", overlay.custom_lexicon)
        self.assertIn("официант", overlay.loanword_roots)

    def test_guard_blocks_kazakhstan_false_peeling_stem(self):
        guard = RegressionGuard()
        ok, reason = guard.validate_candidate("қазақс")
        self.assertFalse(ok)
        self.assertIn("Reserved native root", reason)
```

- [ ] **Step 2: Run `pytest` to verify the test fails**

Run:
```powershell
Set-Location "c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection"; $env:PYTHONIOENCODING="utf-8"; C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_continuous_learning_loop.py -v
```
Expected: FAIL with `TypeError: DynamicFSTOverlay.__init__() got an unexpected keyword argument 'lexicon_path'`.

- [ ] **Step 3: Modify `src/auto_fst/overlay.py` and `src/auto_fst/guard.py` (and sync to `hf_space/auto_fst/`)**

In `src/auto_fst/overlay.py`, add `tempfile` import and default lexicon path resolution near the top of the file, update `DynamicFSTOverlay.__init__`, and update `save_to_json`, `load_from_json`, and `reload_discovered_lexicon`:

```python
import os
import json
import re
import tempfile
from typing import Dict, List, Optional
from fst_analyzer import AdvancedKazakhFSTAnalyzer, COMMON_LOANWORD_ROOTS

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if not os.path.isdir(os.path.join(_PROJECT_ROOT, "data")):
    _PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_DISCOVERED_LEXICON_PATH = os.path.join(_PROJECT_ROOT, "data", "discovered_lexicon.json")
```

Update `DynamicFSTOverlay.__init__` in `src/auto_fst/overlay.py`:

```python
class DynamicFSTOverlay(AdvancedKazakhFSTAnalyzer):
    def __init__(
        self,
        normalizer: Optional[RussianLayoutNormalizer] = None,
        lexicon_path: Optional[str] = None,
        auto_load_discovered: bool = True,
    ):
        super().__init__()
        self.normalizer = normalizer or RussianLayoutNormalizer()
        self.restorer = MorphophonologicalRestorer()
        self.lexicon_path = lexicon_path or DEFAULT_DISCOVERED_LEXICON_PATH
        self.custom_lexicon: Dict[str, dict] = {}
        if auto_load_discovered and self.lexicon_path and os.path.isfile(self.lexicon_path):
            self.load_from_json(self.lexicon_path)
        else:
            # Initialize roots with longest-match-first sorting
            self._refresh_roots()
```

Update `save_to_json`, `load_from_json`, and add `reload_discovered_lexicon` at the bottom of `src/auto_fst/overlay.py`:

```python
    def save_to_json(self, path: Optional[str] = None) -> None:
        target_path = path or self.lexicon_path
        target_dir = os.path.dirname(os.path.abspath(target_path))
        os.makedirs(target_dir, exist_ok=True)
        data = {
            "version": "1.0.0",
            "roots": self.custom_lexicon,
        }
        tmp_fd, tmp_path = tempfile.mkstemp(dir=target_dir, prefix="lexicon_", suffix=".tmp")
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, target_path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def load_from_json(self, path: Optional[str] = None) -> int:
        target_path = path or self.lexicon_path
        if not target_path or not os.path.isfile(target_path):
            return 0
        try:
            with open(target_path, "r", encoding="utf-8") as f:
                content = f.read().strip()
            if not content:
                return 0
            data = json.loads(content)
        except Exception:
            return 0
        if not isinstance(data, dict):
            return 0
        roots = data.get("roots", {})
        if not isinstance(roots, dict):
            return 0
        count = 0
        for r, meta in roots.items():
            if isinstance(r, str) and r.strip():
                self.custom_lexicon[r.strip().lower()] = meta if isinstance(meta, dict) else {"origin": "auto_induced"}
                count += 1
        self._refresh_roots()
        return count

    def reload_discovered_lexicon(self, path: Optional[str] = None) -> int:
        """Hot-reloads discovered roots from JSON into custom_lexicon and refreshes loanword_roots."""
        target_path = path or self.lexicon_path
        self.custom_lexicon.clear()
        count = self.load_from_json(target_path)
        self._refresh_roots()
        return count
```

In `src/auto_fst/guard.py`, add false-peeling stems (`"қазақстан"`, `"казакстан"`, `"қазақс"`, `"казакс"`, `"продук"`, `"продукт"`, `"продукты"`) to `RESERVED_NATIVE_ROOTS` and isolate `RegressionGuard` with `auto_load_discovered=False`:

```python
    # Proper nouns & unassimilated surface forms protected against false suffix peeling
    "қазақстан", "казакстан", "қазақс", "казакс", "продук", "продукт", "продукты"
}


class RegressionGuard:
    def __init__(self):
        self.baseline_overlay = DynamicFSTOverlay(auto_load_discovered=False)
        self.golden_parses = [self.baseline_overlay.analyze_and_segment(s) for s in GOLDEN_SENTENCES]

    def validate_candidate(self, candidate_root: str) -> Tuple[bool, str]:
        c_clean = candidate_root.strip().lower()
        if len(c_clean) < 3:
            return False, f"Candidate '{c_clean}' does not meet minimum length requirement (>= 3 chars)."

        if c_clean in RESERVED_NATIVE_ROOTS:
            return False, f"Reserved native root collision: '{c_clean}' is a protected grammatical word."

        # Sandbox testing with isolated overlay
        sandbox_overlay = DynamicFSTOverlay(auto_load_discovered=False)
        sandbox_overlay.register_root(c_clean)
```

Copy `src/auto_fst/overlay.py` to `hf_space/auto_fst/overlay.py` and `src/auto_fst/guard.py` to `hf_space/auto_fst/guard.py`.

- [ ] **Step 4: Run `pytest` to verify Task 1 and existing overlay/guard tests pass**

Run:
```powershell
Set-Location "c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection"; $env:PYTHONIOENCODING="utf-8"; C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_continuous_learning_loop.py tests/test_auto_fst_overlay.py tests/test_auto_fst_guard.py -v
```
Expected: PASS (all tests in `test_continuous_learning_loop.py`, `test_auto_fst_overlay.py`, and `test_auto_fst_guard.py` pass).

- [ ] **Step 5: Commit Task 1**

```powershell
git add src/auto_fst/overlay.py src/auto_fst/guard.py hf_space/auto_fst/overlay.py hf_space/auto_fst/guard.py tests/test_continuous_learning_loop.py
git commit -m "feat(auto-fst): add automatic discovered lexicon loading and atomic hot-reload to DynamicFSTOverlay"
```

---

### Task 2: Persistent Candidate Buffer, Morphophonological Promotion, and Batch Replay in `AutoFSTSentinel` (`models/fst_sentinel.py`)

**Files:**
- Modify: `models/fst_sentinel.py:1-285`
- Test: `tests/test_continuous_learning_loop.py`

**Interfaces:**
- Consumes: `DynamicFSTOverlay`, `AutoFSTInducer`, `MorphophonologicalRestorer`, `RegressionGuard`
- Produces:
  - `passes_morphophonological_promotion(stem: str, entry: Dict[str, Any], min_distinct_posts: int = 3, min_distinct_affixes: int = 2, allow_end_of_batch_paradigm: bool = False) -> Tuple[bool, str]`
  - `AutoFSTSentinel.__init__(..., buffer_path: Optional[str] = None, enable_morphophonological_promotion: bool = True, dry_run: bool = False)`
  - `AutoFSTSentinel.load_buffer(self, path: Optional[str] = None) -> int`
  - `AutoFSTSentinel.save_buffer(self, path: Optional[str] = None) -> None`
  - `AutoFSTSentinel.replay_staged_batches(self, staged_dir: str = "data/threads_staged", force_replay: bool = True) -> SentinelRunStats`

- [ ] **Step 1: Add failing tests for Task 2 in `tests/test_continuous_learning_loop.py`**

Append `TestTask2SentinelBufferAndPromotion` to `tests/test_continuous_learning_loop.py`:

```python
from models.fst_sentinel import (
    AutoFSTSentinel,
    passes_morphophonological_promotion,
)


class TestTask2SentinelBufferAndPromotion(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.lexicon_path = os.path.join(self.tmpdir.name, "discovered_lexicon.json")
        self.buffer_path = os.path.join(self.tmpdir.name, "sentinel_buffer.json")
        self.audit_path = os.path.join(self.tmpdir.name, "sentinel_audit.json")
        self.staged_dir = os.path.join(self.tmpdir.name, "threads_staged")
        os.makedirs(self.staged_dir, exist_ok=True)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_persistent_buffer_roundtrip_and_set_serialization(self):
        sentinel1 = AutoFSTSentinel(
            lexicon_path=self.lexicon_path,
            buffer_path=self.buffer_path,
            audit_path=self.audit_path,
            min_distinct_posts=3,
            min_distinct_affixes=2,
        )
        batch1 = {
            "schema_version": "1.0",
            "batch_id": "b1",
            "verified": True,
            "items": [
                {
                    "comment_id": "c1",
                    "post_id": "post_1",
                    "text_anonymized": "Кеше трендтен жаңа видео көрдім.",
                    "verified": True,
                    "discarded": False,
                }
            ],
        }
        sentinel1.process_batch(batch1)
        self.assertTrue(os.path.isfile(self.buffer_path))

        with open(self.buffer_path, "r", encoding="utf-8") as f:
            raw_buf = json.load(f)
        self.assertIn("candidates", raw_buf)
        self.assertIn("тренд", raw_buf["candidates"])
        # Verify JSON lists are sorted strings, not Python set reprs
        self.assertIsInstance(raw_buf["candidates"]["тренд"]["posts"], list)
        self.assertIsInstance(raw_buf["candidates"]["тренд"]["affixes"], list)

        # Second sentinel instance loads persisted buffer and continues accumulation
        sentinel2 = AutoFSTSentinel(
            lexicon_path=self.lexicon_path,
            buffer_path=self.buffer_path,
            audit_path=self.audit_path,
            min_distinct_posts=3,
            min_distinct_affixes=2,
        )
        self.assertIn("тренд", sentinel2.buffer)
        self.assertIsInstance(sentinel2.buffer["тренд"]["posts"], set)
        self.assertIsInstance(sentinel2.buffer["тренд"]["affixes"], set)
        self.assertIn("post_1", sentinel2.buffer["тренд"]["posts"])

    def test_corrupted_or_empty_buffer_file_handled_gracefully(self):
        with open(self.buffer_path, "w", encoding="utf-8") as f:
            f.write("{invalid json")

        sentinel = AutoFSTSentinel(
            lexicon_path=self.lexicon_path,
            buffer_path=self.buffer_path,
            audit_path=self.audit_path,
        )
        self.assertEqual(sentinel.buffer, {})

        # Empty file check
        with open(self.buffer_path, "w", encoding="utf-8") as f:
            f.write("")
        self.assertEqual(sentinel.load_buffer(), 0)
        self.assertEqual(sentinel.buffer, {})

    def test_morphophonological_promotion_and_batch_replay(self):
        ok_voiceless, rule_name = passes_morphophonological_promotion(
            "официант",
            {
                "posts": {"p1"},
                "affixes": {"тан"},
                "count": 1,
                "harmony": "hard",
                "coda": "voiceless",
            },
            min_distinct_posts=3,
            min_distinct_affixes=2,
        )
        self.assertTrue(ok_voiceless)
        self.assertEqual(rule_name, "voiceless_coda_assimilation")

        # Write two verified batch files into staged_dir (one marked sentinel_processed=True)
        b1_path = os.path.join(self.staged_dir, "batch_01.json")
        b2_path = os.path.join(self.staged_dir, "batch_02.json")
        with open(b1_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "batch_id": "batch_01",
                    "verified": True,
                    "sentinel_processed": True,
                    "items": [
                        {
                            "comment_id": "c1",
                            "post_id": "p1",
                            "text_anonymized": "Официанттан бос орын сұрап, бізді мазақтап күлді.",
                            "verified": True,
                            "discarded": False,
                        }
                    ],
                },
                f,
                ensure_ascii=False,
            )
        with open(b2_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "batch_id": "batch_02",
                    "verified": True,
                    "sentinel_processed": False,
                    "items": [
                        {
                            "comment_id": "c2",
                            "post_id": "p2",
                            "text_anonymized": "Кеше қазақша сөйлеген қонақтарға жақсы қызмет көрсетті.",
                            "verified": True,
                            "discarded": False,
                        },
                        {
                            "comment_id": "c3",
                            "post_id": "p3",
                            "text_anonymized": "Ол қазақша күшті сөйлейді екен.",
                            "verified": True,
                            "discarded": False,
                        },
                    ],
                },
                f,
                ensure_ascii=False,
            )

        sentinel = AutoFSTSentinel(
            lexicon_path=self.lexicon_path,
            buffer_path=self.buffer_path,
            audit_path=self.audit_path,
        )
        stats = sentinel.replay_staged_batches(staged_dir=self.staged_dir, force_replay=True)
        self.assertEqual(stats.batches_processed, 2)
        self.assertEqual(stats.comments_scored, 3)
        self.assertIn("официант", stats.promoted_stems)
        self.assertIn("сөйле", stats.promoted_stems)
        self.assertIn("официант", sentinel.overlay.custom_lexicon)
        self.assertIn("сөйле", sentinel.overlay.custom_lexicon)
```

- [ ] **Step 2: Run `pytest` to verify the new tests fail**

Run:
```powershell
Set-Location "c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection"; $env:PYTHONIOENCODING="utf-8"; C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_continuous_learning_loop.py -v
```
Expected: FAIL with `ImportError: cannot import name 'passes_morphophonological_promotion' from 'models.fst_sentinel'`.

- [ ] **Step 3: Implement persistent buffer, morphophonological promotion, and batch replay in `models/fst_sentinel.py`**

Update `models/fst_sentinel.py` with the following complete implementation:

```python
# -*- coding: utf-8 -*-
"""
models/fst_sentinel.py: Auto-FST Sentinel and continuous morphological lexicon induction engine.
Scans verified human social comments, extracts novel roots via affix peeling and morphophonological checks,
persists cross-run candidate buffers, and promotes validated roots to DynamicFSTOverlay while rejecting AI spam.
"""

from __future__ import annotations

import datetime
import glob
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

# Ensure project root is on sys.path
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.auto_fst.overlay import DynamicFSTOverlay
from src.auto_fst.inducer import AutoFSTInducer, InductionResult
from src.auto_fst.phonology import MorphophonologicalRestorer
from src.auto_fst.guard import RegressionGuard, RESERVED_NATIVE_ROOTS
from models.document_detector import ONNXDualStreamDetector


VOICELESS_CODAS = set("пфкқтсшщхцч")
VOICED_ONSET_CONFLICTS = set("дгғблм")
STRICT_VOICELESS_ASSIMILATION_ONSETS = set("тқкп")


def passes_coda_assimilation(stem: str, suffix: str) -> bool:
    """
    Verifies that stem coda and affix onset satisfy Kazakh assimilation rules.

    Args:
        stem: Candidate root stem string.
        suffix: Extracted suffix string (e.g. '-дан', 'ден', '-тық').

    Returns:
        True if the combination satisfies phonotactic assimilation, False otherwise.
    """
    if not stem or not suffix:
        return True

    last_char = stem[-1].lower()
    suffix_clean = suffix.lstrip("-")
    if not suffix_clean:
        return True
    first_char = suffix_clean[0].lower()

    # If stem ends in voiceless consonant:
    if last_char in VOICELESS_CODAS:
        # Suffix cannot begin with voiced consonant when voiceless variant exists
        if first_char in VOICED_ONSET_CONFLICTS:
            return False
    else:
        # If stem ends in vowel or voiced consonant:
        # Suffix starting with 'т' (e.g. -тан/-тен, -тық/-тік, -тау/-теу) is invalid
        if first_char == "т" and suffix_clean in {"тан", "тен", "тық", "тік", "тау", "теу"}:
            return False

    return True


def passes_morphophonological_promotion(
    stem: str,
    entry: Dict[str, Any],
    min_distinct_posts: int = 3,
    min_distinct_affixes: int = 2,
    allow_end_of_batch_paradigm: bool = False,
) -> Tuple[bool, str]:
    """
    Evaluates whether a buffered candidate stem satisfies promotion criteria:
      1. Cross-post paradigm threshold: distinct_posts >= min_distinct_posts and distinct_affixes >= min_distinct_affixes.
      2. Strict voiceless coda assimilation: stem length >= 4, voiceless consonant coda, and at least one suffix
         starting with a voiceless stop onset ('т', 'қ', 'к', 'п') satisfying bilateral assimilation.
      3. End-of-batch multi-post paradigm: distinct_posts >= 2, distinct_affixes >= 2, stem length >= 4,
         and all observed suffixes satisfy coda assimilation.
    """
    posts: Set[str] = set(entry.get("posts", set()))
    affixes: Set[str] = set(entry.get("affixes", set()))
    coda: str = str(entry.get("coda", "voiced"))

    if len(posts) >= min_distinct_posts and len(affixes) >= min_distinct_affixes:
        return True, "cross_post_recurrence"

    if (
        coda == "voiceless"
        and len(stem) >= 4
        and affixes
        and all(passes_coda_assimilation(stem, sfx) for sfx in affixes)
        and any(
            sfx.lstrip("-")[0].lower() in STRICT_VOICELESS_ASSIMILATION_ONSETS
            for sfx in affixes
            if sfx.lstrip("-")
        )
    ):
        return True, "voiceless_coda_assimilation"

    if (
        allow_end_of_batch_paradigm
        and len(posts) >= 2
        and len(affixes) >= 2
        and len(stem) >= 4
        and all(passes_coda_assimilation(stem, sfx) for sfx in affixes)
    ):
        return True, "multi_post_paradigm"

    return False, ""


@dataclass
class SentinelRunStats:
    """Audit and runtime metrics container for an AutoFSTSentinel run."""
    run_timestamp: str = field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())
    batches_processed: int = 0
    comments_scored: int = 0
    ai_spam_rejected: int = 0
    human_accepted: int = 0
    promoted_stems: List[str] = field(default_factory=list)
    pending_buffer_size: int = 0
    guard_rejections: List[Tuple[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_timestamp": self.run_timestamp,
            "batches_processed": self.batches_processed,
            "comments_scored": self.comments_scored,
            "ai_spam_rejected": self.ai_spam_rejected,
            "human_accepted": self.human_accepted,
            "promoted_stems": self.promoted_stems,
            "pending_buffer_size": self.pending_buffer_size,
            "guard_rejections": self.guard_rejections,
        }


class AutoFSTSentinel:
    """
    Continuous active-learning sentinel:
    1. Filters verified social comments via ONNXDualStreamDetector (rejecting AI spam).
    2. Identifies unknown words and peels legitimate Kazakh suffixes.
    3. Maintains persistent cross-post memory buffer (data/sentinel_buffer.json) for candidate root recurrence.
    4. Validates and promotes candidates to DynamicFSTOverlay with RegressionGuard.
    """

    def __init__(
        self,
        detector: Optional[Any] = None,
        overlay: Optional[DynamicFSTOverlay] = None,
        inducer: Optional[AutoFSTInducer] = None,
        restorer: Optional[MorphophonologicalRestorer] = None,
        guard: Optional[RegressionGuard] = None,
        min_distinct_posts: int = 3,
        min_distinct_affixes: int = 2,
        lexicon_path: str = "data/discovered_lexicon.json",
        audit_path: str = "data/sentinel_audit.json",
        buffer_path: Optional[str] = None,
        enable_morphophonological_promotion: bool = True,
        dry_run: bool = False,
    ) -> None:
        self.min_distinct_posts = int(min_distinct_posts)
        self.min_distinct_affixes = int(min_distinct_affixes)
        self.lexicon_path = lexicon_path
        self.audit_path = audit_path
        self.enable_morphophonological_promotion = bool(enable_morphophonological_promotion)
        self.dry_run = bool(dry_run)

        if buffer_path is not None:
            self.buffer_path = buffer_path
        elif lexicon_path == "data/discovered_lexicon.json":
            self.buffer_path = "data/sentinel_buffer.json"
        else:
            self.buffer_path = os.path.join(
                os.path.dirname(os.path.abspath(lexicon_path)),
                "sentinel_buffer.json",
            )

        self.detector = detector or ONNXDualStreamDetector()
        self.overlay = overlay or DynamicFSTOverlay(
            lexicon_path=self.lexicon_path,
            auto_load_discovered=os.path.isfile(self.lexicon_path),
        )
        self.inducer = inducer or AutoFSTInducer()
        self.restorer = restorer or MorphophonologicalRestorer()
        self.guard = guard or RegressionGuard()

        # Candidate buffer: Map[canon_stem -> dict]
        self.buffer: Dict[str, Dict[str, Any]] = {}

        # Load existing discovered lexicon if present
        if os.path.isfile(self.lexicon_path):
            try:
                self.overlay.load_from_json(self.lexicon_path)
            except Exception:
                pass

        # Load persistent candidate buffer if present
        self.load_buffer()

    def load_buffer(self, path: Optional[str] = None) -> int:
        """
        Loads persisted candidate buffer from JSON, converting sorted lists back into Python sets.
        Gracefully handles missing, empty, or corrupted JSON files.
        """
        target_path = path or self.buffer_path
        if not target_path or not os.path.isfile(target_path):
            return 0
        try:
            with open(target_path, "r", encoding="utf-8") as f:
                raw_text = f.read().strip()
            if not raw_text:
                self.buffer = {}
                return 0
            payload = json.loads(raw_text)
        except Exception:
            self.buffer = {}
            return 0

        if not isinstance(payload, dict):
            self.buffer = {}
            return 0

        candidates = payload.get("candidates", payload if "candidates" not in payload else {})
        if not isinstance(candidates, dict):
            self.buffer = {}
            return 0

        loaded = 0
        for stem, meta in candidates.items():
            if not isinstance(stem, str) or not isinstance(meta, dict):
                continue
            canon_stem = stem.strip().lower()
            if not canon_stem or canon_stem in RESERVED_NATIVE_ROOTS:
                continue
            if canon_stem in self.overlay.custom_lexicon:
                continue

            raw_posts = meta.get("posts", [])
            raw_affixes = meta.get("affixes", [])
            posts_set = {str(p) for p in raw_posts if str(p).strip()} if isinstance(raw_posts, (list, set, tuple)) else set()
            affixes_set = {str(a) for a in raw_affixes if str(a).strip()} if isinstance(raw_affixes, (list, set, tuple)) else set()

            self.buffer[canon_stem] = {
                "posts": posts_set,
                "affixes": affixes_set,
                "count": int(meta.get("count", max(1, len(posts_set)))),
                "harmony": str(meta.get("harmony", "hard")),
                "coda": str(meta.get("coda", "voiced")),
            }
            loaded += 1

        return loaded

    def save_buffer(self, path: Optional[str] = None) -> None:
        """
        Atomically saves current candidate buffer to JSON, converting sets to sorted lists.
        """
        if self.dry_run:
            return
        target_path = path or self.buffer_path
        target_dir = os.path.dirname(os.path.abspath(target_path))
        os.makedirs(target_dir, exist_ok=True)

        serialized_candidates: Dict[str, Dict[str, Any]] = {}
        for stem in sorted(self.buffer.keys()):
            entry = self.buffer[stem]
            serialized_candidates[stem] = {
                "posts": sorted(list(entry.get("posts", set()))),
                "affixes": sorted(list(entry.get("affixes", set()))),
                "count": int(entry.get("count", 0)),
                "harmony": str(entry.get("harmony", "hard")),
                "coda": str(entry.get("coda", "voiced")),
            }

        payload = {
            "version": "1.0.0",
            "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "pending_count": len(serialized_candidates),
            "candidates": serialized_candidates,
        }

        tmp_fd, tmp_path = tempfile.mkstemp(dir=target_dir, prefix="sentinel_buf_", suffix=".tmp")
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, target_path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def _try_promote_candidate(
        self,
        canon_stem: str,
        entry: Dict[str, Any],
        stats: SentinelRunStats,
        allow_end_of_batch_paradigm: bool = False,
    ) -> bool:
        if self.enable_morphophonological_promotion:
            should_promote, promotion_rule = passes_morphophonological_promotion(
                canon_stem,
                entry,
                min_distinct_posts=self.min_distinct_posts,
                min_distinct_affixes=self.min_distinct_affixes,
                allow_end_of_batch_paradigm=allow_end_of_batch_paradigm,
            )
        else:
            should_promote = (
                len(entry["posts"]) >= self.min_distinct_posts
                and len(entry["affixes"]) >= self.min_distinct_affixes
            )
            promotion_rule = "cross_post_recurrence" if should_promote else ""

        if not should_promote:
            return False

        ok, reason = self.guard.validate_candidate(canon_stem)
        if ok:
            metadata = {
                "harmony": entry["harmony"],
                "coda": entry["coda"],
                "origin": "threads_sentinel",
                "promotion_rule": promotion_rule,
                "occurrences": entry["count"],
                "distinct_posts": len(entry["posts"]),
                "suffix_count": len(entry["affixes"]),
                "observed_affixes": sorted(list(entry["affixes"])),
                "induced_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
            self.overlay.register_root(canon_stem, metadata)
            if canon_stem not in stats.promoted_stems:
                stats.promoted_stems.append(canon_stem)
            self.buffer.pop(canon_stem, None)
            return True
        else:
            if (canon_stem, reason) not in stats.guard_rejections:
                stats.guard_rejections.append((canon_stem, reason))
            return False

    def process_batch(self, batch_data: Dict[str, Any]) -> SentinelRunStats:
        """
        Processes a staged Threads batch adhering to the Sentinel specification.
        """
        stats = SentinelRunStats(batches_processed=1)
        items = batch_data.get("items", [])

        for item in items:
            if not item.get("verified") or item.get("discarded"):
                continue

            stats.comments_scored += 1
            text = str(item.get("text_anonymized") or item.get("text") or "").strip()
            if not text:
                continue

            # 1. AI Contamination Gate
            det_res = self.detector.predict_document(text)
            is_ai = bool(
                det_res.document_ai_probability >= self.detector.calibrated_threshold
                or det_res.verdict == "Machine-Generated"
            )
            if is_ai:
                stats.ai_spam_rejected += 1
                continue

            stats.human_accepted += 1
            post_id = str(item.get("post_id") or item.get("comment_id") or "p_default")

            # 2. Tokenize and inspect candidate words
            words = re.findall(r"[а-яёәіңғүұқөһА-ЯЁӘІҢҒҮҰҚӨҺa-zA-Z0-9\-]+", text)
            for token in words:
                token_clean = token.strip().lower()
                if len(token_clean) < 4:
                    continue

                if token_clean in self.overlay.custom_lexicon:
                    continue
                if hasattr(self.overlay, "loanword_roots") and token_clean in self.overlay.loanword_roots:
                    continue
                if token_clean in RESERVED_NATIVE_ROOTS:
                    continue

                # 3. Induce stem via affix peeling
                cand = self.inducer.induce_stem(token_clean)
                if cand is None or not cand.suffixes:
                    continue

                # 4. Check Coda Assimilation
                first_sfx = cand.suffixes[0]
                if not passes_coda_assimilation(cand.stem, first_sfx):
                    continue

                # 5. Restore Canonical Stem
                known_custom = set(self.overlay.custom_lexicon.keys())
                canon_stem = self.restorer.restore_stem(cand.stem.lower(), first_sfx, known_custom)
                if len(canon_stem) < 3 or canon_stem in RESERVED_NATIVE_ROOTS:
                    continue
                if canon_stem in self.overlay.custom_lexicon:
                    continue

                # 6. Accumulate into Memory Buffer
                entry = self.buffer.setdefault(
                    canon_stem,
                    {
                        "posts": set(),
                        "affixes": set(),
                        "count": 0,
                        "harmony": cand.harmony,
                        "coda": cand.coda,
                    },
                )
                entry["posts"].add(post_id)
                entry["affixes"].add(first_sfx)
                entry["count"] += 1
                entry["harmony"] = cand.harmony
                entry["coda"] = cand.coda

                # 7. Check immediate promotion threshold (Cross-Post >= min_distinct_posts or Strict Voiceless Coda)
                self._try_promote_candidate(
                    canon_stem,
                    entry,
                    stats,
                    allow_end_of_batch_paradigm=False,
                )

        # 8. End-of-batch multi-post paradigm evaluation (for stems recurring across >= 2 posts & >= 2 affixes)
        if self.enable_morphophonological_promotion:
            for canon_stem in list(self.buffer.keys()):
                entry = self.buffer.get(canon_stem)
                if entry is not None:
                    self._try_promote_candidate(
                        canon_stem,
                        entry,
                        stats,
                        allow_end_of_batch_paradigm=True,
                    )

        stats.pending_buffer_size = len(self.buffer)
        self.save_buffer()
        self.save_discovered_lexicon()
        self.save_audit(stats)
        return stats

    def replay_staged_batches(
        self,
        staged_dir: str = "data/threads_staged",
        force_replay: bool = True,
    ) -> SentinelRunStats:
        """
        Replays verified staged batches in staged_dir through the sentinel pipeline,
        persisting the accumulated candidate buffer and promoted lexicon roots.
        """
        aggregate_stats = SentinelRunStats(batches_processed=0)
        if not os.path.isdir(staged_dir):
            aggregate_stats.pending_buffer_size = len(self.buffer)
            return aggregate_stats

        batch_files = sorted(glob.glob(os.path.join(staged_dir, "batch_*.json")))
        for filepath in batch_files:
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    batch_data = json.load(f)
            except Exception:
                continue

            if not batch_data.get("verified", False):
                continue
            if not force_replay and batch_data.get("sentinel_processed", False):
                continue

            st = self.process_batch(batch_data)
            aggregate_stats.batches_processed += st.batches_processed
            aggregate_stats.comments_scored += st.comments_scored
            aggregate_stats.ai_spam_rejected += st.ai_spam_rejected
            aggregate_stats.human_accepted += st.human_accepted
            for stem in st.promoted_stems:
                if stem not in aggregate_stats.promoted_stems:
                    aggregate_stats.promoted_stems.append(stem)
            for rej in st.guard_rejections:
                if rej not in aggregate_stats.guard_rejections:
                    aggregate_stats.guard_rejections.append(rej)

        aggregate_stats.pending_buffer_size = len(self.buffer)
        return aggregate_stats

    def save_discovered_lexicon(self) -> None:
        """Saves current custom roots to discovered lexicon JSON."""
        if self.dry_run:
            return
        self.overlay.save_to_json(self.lexicon_path)

    def save_audit(self, stats: SentinelRunStats) -> None:
        """Atomically saves run statistics to sentinel audit JSON log with historical log."""
        if self.dry_run:
            return
        target_dir = os.path.dirname(os.path.abspath(self.audit_path))
        os.makedirs(target_dir, exist_ok=True)
        history: List[Dict[str, Any]] = []
        if os.path.isfile(self.audit_path):
            try:
                with open(self.audit_path, "r", encoding="utf-8") as f:
                    existing = json.load(f)
                    if isinstance(existing, dict):
                        if "history" in existing and isinstance(existing["history"], list):
                            history = existing["history"]
                        else:
                            clean_copy = {k: v for k, v in existing.items() if k != "history"}
                            history = [clean_copy]
                    elif isinstance(existing, list):
                        history = existing
            except Exception:
                history = []

        current_run = stats.to_dict()
        history.append(current_run)

        audit_payload = dict(current_run)
        audit_payload["history"] = history

        tmp_fd, tmp_path = tempfile.mkstemp(dir=target_dir, prefix="audit_", suffix=".tmp")
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                json.dump(audit_payload, f, indent=2, ensure_ascii=False)
            os.replace(tmp_path, self.audit_path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
```

- [ ] **Step 4: Run `pytest` to verify Task 2 and existing sentinel tests pass**

Run:
```powershell
Set-Location "c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection"; $env:PYTHONIOENCODING="utf-8"; C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_continuous_learning_loop.py tests/test_fst_sentinel.py tests/test_sentinel_daemon.py tests/test_run_threads_sentinel.py -v
```
Expected: PASS (all new and existing sentinel tests pass).

- [ ] **Step 5: Commit Task 2**

```powershell
git add models/fst_sentinel.py tests/test_continuous_learning_loop.py
git commit -m "feat(sentinel): add persistent candidate buffer, morphophonological promotion, and batch replay"
```

---

### Task 3: Dynamic Morphology Gate Synchronization & Lexicon Hot-Reload in Detectors (`models/heuristic_detector.py` & `models/document_detector.py`)

**Files:**
- Modify: `models/heuristic_detector.py:157-266`
- Modify: `models/document_detector.py:456-464,616-625`
- Modify: `hf_space/models/heuristic_detector.py`
- Modify: `hf_space/models/document_detector.py`
- Test: `tests/test_continuous_learning_loop.py`

**Interfaces:**
- Consumes: `DynamicFSTOverlay` (`reload_discovered_lexicon`, `loanword_roots`, `custom_lexicon`)
- Produces:
  - `OfflineHeuristicDetector._sync_loanword_set(self) -> None`
  - `OfflineHeuristicDetector.reload_lexicon(self, lexicon_path: Optional[str] = None) -> int`
  - `ONNXDualStreamDetector.reload_lexicon(self, lexicon_path: Optional[str] = None) -> int`

- [ ] **Step 1: Add failing tests for Task 3 in `tests/test_continuous_learning_loop.py`**

Append `TestTask3DetectorDynamicGateAdaptation` to `tests/test_continuous_learning_loop.py`:

```python
from models.heuristic_detector import OfflineHeuristicDetector
from models.document_detector import ONNXDualStreamDetector


class TestTask3DetectorDynamicGateAdaptation(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.lexicon_path = os.path.join(self.tmpdir.name, "discovered_lexicon.json")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_heuristic_detector_adapts_dynamic_gate_without_restart(self):
        overlay = DynamicFSTOverlay(lexicon_path=self.lexicon_path, auto_load_discovered=False)
        detector = OfflineHeuristicDetector(fst_overlay=overlay)

        comment = "Официанттан бос орын сұрап, бізді мазақтап күлді."
        gate_before = detector.compute_dynamic_gate(comment)

        # Register roots on overlay directly -> detector must dynamically sync loanword_set
        overlay.register_root("официант", {"harmony": "hard", "coda": "voiceless"})
        overlay.register_root("мазақ", {"harmony": "hard", "coda": "voiceless"})
        gate_after = detector.compute_dynamic_gate(comment)

        self.assertLess(
            gate_after,
            gate_before,
            "Dynamic gate g must decrease (increasing morphological weight 1 - g) when novel roots are recognized",
        )

    def test_onnx_dual_stream_detector_reload_lexicon(self):
        writer = DynamicFSTOverlay(lexicon_path=self.lexicon_path, auto_load_discovered=False)
        writer.register_root("официант", {"harmony": "hard", "coda": "voiceless"})
        writer.register_root("мазақ", {"harmony": "hard", "coda": "voiceless"})
        writer.save_to_json(self.lexicon_path)

        onnx_det = ONNXDualStreamDetector(model_path="non_existent.onnx")
        loaded_count = onnx_det.reload_lexicon(self.lexicon_path)
        self.assertEqual(loaded_count, 2)
        self.assertIn("официант", onnx_det.fallback_detector.loanword_set)
        self.assertIn("мазақ", onnx_det.fallback_detector.loanword_set)
```

- [ ] **Step 2: Run `pytest` to verify the new tests fail**

Run:
```powershell
Set-Location "c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection"; $env:PYTHONIOENCODING="utf-8"; C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_continuous_learning_loop.py -v
```
Expected: FAIL (`gate_after` equals `gate_before` and `AttributeError: 'ONNXDualStreamDetector' object has no attribute 'reload_lexicon'`).

- [ ] **Step 3: Implement `_sync_loanword_set` and `reload_lexicon` in `models/heuristic_detector.py` and `models/document_detector.py`**

In `models/heuristic_detector.py`, add `_sync_loanword_set(self)` and `reload_lexicon(self, lexicon_path: Optional[str] = None) -> int`, and call `self._sync_loanword_set()` at the start of `compute_dynamic_gate` and `_score_chunk`:

```python
    def __init__(
        self,
        calibrated_threshold: float = 0.9980,
        fst_overlay: Optional[Any] = None,
        profiler: Optional[MultiModelGeneratorProfiler] = None,
    ):
        self.calibrated_threshold = float(calibrated_threshold)
        self.chunker = SentencePreservingChunker(max_words=200, overlap_sentences=1)
        self.aggregator = DocumentAggregator(calibrated_threshold=self.calibrated_threshold)
        self.fst = fst_overlay if fst_overlay is not None else DynamicFSTOverlay()
        self.profiler = profiler if profiler is not None else MultiModelGeneratorProfiler(fst_overlay=self.fst)
        self.loanword_set: set[str] = set()
        self._sync_loanword_set()
        self.ai_regex = [re.compile(p, re.IGNORECASE | re.UNICODE) for p in self.AI_MARKERS]
        self.calque_regex = [
            re.compile(p, re.IGNORECASE | re.UNICODE) for p in self.CALQUE_AND_INVARIANT_AI_PATTERNS
        ]
        self.human_regex = [re.compile(p, re.IGNORECASE | re.UNICODE) for p in self.HUMAN_MARKERS]

    def _sync_loanword_set(self) -> None:
        """Synchronizes loanword_set with current DynamicFSTOverlay loanword_roots and custom_lexicon."""
        roots = {r.lower() for r in getattr(self.fst, "loanword_roots", [])}
        custom = {r.lower() for r in getattr(self.fst, "custom_lexicon", {}).keys()}
        self.loanword_set = roots | custom

    def reload_lexicon(self, lexicon_path: Optional[str] = None) -> int:
        """Hot-reloads discovered FST lexicon roots and updates dynamic gate root set without restart."""
        count = 0
        if hasattr(self.fst, "reload_discovered_lexicon"):
            count = self.fst.reload_discovered_lexicon(lexicon_path)
        elif hasattr(self.fst, "load_from_json") and lexicon_path:
            count = self.fst.load_from_json(lexicon_path)
        self._sync_loanword_set()
        if self.profiler is not None and hasattr(self.profiler, "fst") and self.profiler.fst is not self.fst:
            if hasattr(self.profiler.fst, "reload_discovered_lexicon"):
                self.profiler.fst.reload_discovered_lexicon(lexicon_path)
        return count
```

And inside `OfflineHeuristicDetector.compute_dynamic_gate` (right after `if not raw_words: return 0.50`) and `OfflineHeuristicDetector._score_chunk` (at the top of `_score_chunk`), add:

```python
        self._sync_loanword_set()
```

In `models/document_detector.py`, add `reload_lexicon` to `ONNXDualStreamDetector`:

```python
    def reload_lexicon(self, lexicon_path: Optional[str] = None) -> int:
        """
        Hot-reloads discovered FST roots across fallback_detector, morpheme_tokenizer, and profiler.
        """
        count = 0
        if self.fallback_detector is not None and hasattr(self.fallback_detector, "reload_lexicon"):
            count = self.fallback_detector.reload_lexicon(lexicon_path)
        if self.morpheme_tokenizer is not None and hasattr(self.morpheme_tokenizer, "fst"):
            fst_obj = self.morpheme_tokenizer.fst
            if hasattr(fst_obj, "reload_discovered_lexicon"):
                c_tok = fst_obj.reload_discovered_lexicon(lexicon_path)
                count = max(count, c_tok)
        if self.profiler is not None and hasattr(self.profiler, "fst"):
            if hasattr(self.profiler.fst, "reload_discovered_lexicon"):
                self.profiler.fst.reload_discovered_lexicon(lexicon_path)
        return count
```

Synchronize `models/heuristic_detector.py` -> `hf_space/models/heuristic_detector.py` and `models/document_detector.py` -> `hf_space/models/document_detector.py`.

- [ ] **Step 4: Run `pytest` to verify Task 3 and `hf_space` parity tests pass**

Run:
```powershell
Set-Location "c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection"; $env:PYTHONIOENCODING="utf-8"; C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_continuous_learning_loop.py tests/test_heuristic_detector_autofst.py tests/test_onnx_dual_stream_detector.py tests/test_hf_space_bundle.py -v
```
Expected: PASS.

- [ ] **Step 5: Commit Task 3**

```powershell
git add models/heuristic_detector.py models/document_detector.py hf_space/models/heuristic_detector.py hf_space/models/document_detector.py tests/test_continuous_learning_loop.py
git commit -m "feat(detector): synchronize DynamicFSTOverlay lexicon hot-reload with dynamic morphology gate"
```

---

### Task 4: Automated Before-vs-After Evaluator & Shadow Benchmark Quarantine (`models/continuous_evaluator.py`)

**Files:**
- Create: `models/continuous_evaluator.py`
- Test: `tests/test_continuous_learning_loop.py`

**Interfaces:**
- Consumes:
  - `DynamicFSTOverlay`, `RESERVED_NATIVE_ROOTS`, `COMMON_LOANWORD_ROOTS`, `UNINFLECTED_BASE_WORDS`
  - `OfflineHeuristicDetector`, `DomainCalibrator`, `SUPPORTED_DOMAINS`
- Produces:
  - `SocialAdaptationMetrics` dataclass (`comments_evaluated`, `oov_stems_before`, `oov_stems_after`, `oov_reduction_count`, `oov_reduction_rate`, `newly_segmented_tokens`, `newly_recognized_occurrences`, `fpr_before`, `fpr_after`, `mean_gate_before`, `mean_gate_after`, `delta_gate`, `mean_morph_weight_before`, `mean_morph_weight_after`)
  - `ShadowBenchmarkMetrics` dataclass (`documents_evaluated`, `roc_auc_before`, `roc_auc_after`, `fpr_at_95_tpr_before`, `fpr_at_95_tpr_after`, `f1_before`, `f1_after`, `zero_regression_verified`, `quarantined_stems`)
  - `ContinuousLearningEvaluator` class (`evaluate_social_comments`, `evaluate_and_quarantine_benchmark`, `run_evaluation`, `render_markdown_report`)

- [ ] **Step 1: Add failing tests for Task 4 in `tests/test_continuous_learning_loop.py`**

Append `TestTask4ContinuousEvaluatorAndQuarantine` to `tests/test_continuous_learning_loop.py`:

```python
from models.continuous_evaluator import ContinuousLearningEvaluator


class TestTask4ContinuousEvaluatorAndQuarantine(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.staged_dir = os.path.join(self.tmpdir.name, "threads_staged")
        os.makedirs(self.staged_dir, exist_ok=True)
        self.lexicon_path = os.path.join(self.tmpdir.name, "discovered_lexicon.json")
        self.buffer_path = os.path.join(self.tmpdir.name, "sentinel_buffer.json")
        self.eval_json_path = os.path.join(self.tmpdir.name, "continuous_learning_eval.json")
        self.report_md_path = os.path.join(self.tmpdir.name, "report.md")

        # Create staged verified batch
        batch_file = os.path.join(self.staged_dir, "batch_test.json")
        with open(batch_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "batch_id": "batch_test",
                    "verified": True,
                    "items": [
                        {
                            "comment_id": "c1",
                            "post_id": "p1",
                            "text_anonymized": "Официанттан бос орын сұрап, бізді мазақтап күлді.",
                            "verified": True,
                            "discarded": False,
                        },
                        {
                            "comment_id": "c2",
                            "post_id": "p2",
                            "text_anonymized": "Біз қазақша сөйлеген кезде билеттері арзан болды.",
                            "verified": True,
                            "discarded": False,
                        },
                    ],
                },
                f,
                ensure_ascii=False,
            )

        # Create promoted lexicon
        overlay = DynamicFSTOverlay(lexicon_path=self.lexicon_path, auto_load_discovered=False)
        overlay.register_root("официант", {"harmony": "hard", "coda": "voiceless", "origin": "threads_sentinel"})
        overlay.register_root("мазақ", {"harmony": "hard", "coda": "voiceless", "origin": "threads_sentinel"})
        overlay.register_root("билет", {"harmony": "soft", "coda": "voiceless", "origin": "threads_sentinel"})
        overlay.register_root("сөйле", {"harmony": "soft", "coda": "voiced", "origin": "threads_sentinel"})
        overlay.save_to_json(self.lexicon_path)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_before_vs_after_social_and_shadow_evaluation(self):
        evaluator = ContinuousLearningEvaluator(
            staged_dir=self.staged_dir,
            benchmark_path=os.path.join(PROJECT_ROOT, "data", "cross_domain_benchmark.json"),
            lexicon_path=self.lexicon_path,
            buffer_path=self.buffer_path,
            eval_output_path=self.eval_json_path,
            report_output_path=self.report_md_path,
        )
        result = evaluator.run_evaluation(dry_run_benchmark=True)

        social = result["social_adaptation"]
        self.assertEqual(social["comments_evaluated"], 2)
        self.assertLess(social["oov_stems_after"], social["oov_stems_before"])
        self.assertGreater(social["oov_reduction_count"], 0)
        self.assertGreater(social["newly_recognized_occurrences"], 0)
        self.assertEqual(social["fpr_before"], 0.0)
        self.assertEqual(social["fpr_after"], 0.0)
        self.assertLess(social["delta_gate"], 0.0)

        bench = result["shadow_benchmark"]
        self.assertEqual(bench["roc_auc_after"], 1.0)
        self.assertEqual(bench["fpr_at_95_tpr_after"], 0.0)
        self.assertTrue(bench["zero_regression_verified"])

        self.assertTrue(os.path.isfile(self.eval_json_path))
        self.assertTrue(os.path.isfile(self.report_md_path))
        with open(self.report_md_path, "r", encoding="utf-8") as f:
            report_text = f.read()
        self.assertIn("\\begin{table}", report_text)
        self.assertIsNone(EMOJI_RE.search(report_text))

    def test_quarantine_isolates_stem_that_induces_benchmark_regression(self):
        evaluator = ContinuousLearningEvaluator(
            staged_dir=self.staged_dir,
            benchmark_path=os.path.join(PROJECT_ROOT, "data", "cross_domain_benchmark.json"),
            lexicon_path=self.lexicon_path,
            buffer_path=self.buffer_path,
            eval_output_path=self.eval_json_path,
            report_output_path=self.report_md_path,
        )
        synthetic_benchmark = [
            {
                "id": "doc_h1",
                "domain": "news",
                "text": "Ақтөбеде өткен аймақтық жәрмеңкеде жергілікті өндірушілер өз өнімдерін ұсынды.",
                "label": 0,
                "generator": "human",
            },
            {
                "id": "doc_ai1",
                "domain": "news",
                "text": "Сонымен қатар, қорытындылай келе маңызды рөл атқарады және болып табылады.",
                "label": 1,
                "generator": "GPT-4o",
            },
        ]

        # Inject a custom scorer hook where stem "токсик_стем" forces a false positive on human doc
        def mock_score_fn(overlay_obj, records):
            if "токсик_стем" in overlay_obj.custom_lexicon:
                return [0, 1], [0.9995, 0.9995]
            return [0, 1], [0.05, 0.9995]

        candidates = {
            "официант": {"harmony": "hard", "coda": "voiceless"},
            "токсик_стем": {"harmony": "hard", "coda": "voiced"},
        }
        accepted, quarantined = evaluator.quarantine_regressing_stems(
            candidates,
            synthetic_benchmark,
            custom_scorer=mock_score_fn,
        )
        self.assertIn("официант", accepted)
        self.assertNotIn("токсик_стем", accepted)
        self.assertEqual(len(quarantined), 1)
        self.assertEqual(quarantined[0]["stem"], "токсик_стем")
```

- [ ] **Step 2: Run `pytest` to verify the new tests fail**

Run:
```powershell
Set-Location "c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection"; $env:PYTHONIOENCODING="utf-8"; C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_continuous_learning_loop.py -v
```
Expected: FAIL with `ModuleNotFoundError: No module named 'models.continuous_evaluator'`.

- [ ] **Step 3: Implement `models/continuous_evaluator.py`**

Create `models/continuous_evaluator.py`:

```python
# -*- coding: utf-8 -*-
"""
models/continuous_evaluator.py: Before-vs-After Continuous Learning Evaluator and
Shadow Benchmark Regression Quarantine Engine.

Evaluates:
  1. Verified Human Social Media Comments (data/threads_staged/*.json):
     - OOV stem reduction (count and percentage)
     - Newly segmented / lexicon-recognized token occurrences
     - False-Positive Rate (FPR) at calibrated threshold tau = 0.9980
     - Mean dynamic morphology gate shift (Delta g = g_after - g_before)
  2. Phase 4 500-Document Cross-Domain Benchmark (data/cross_domain_benchmark.json):
     - Asserts zero regression on aggregate ROC-AUC (1.0000) and FPR@95%TPR (0.0000)
     - Automatically quarantines any induced stem that causes a benchmark regression
"""

from __future__ import annotations

import datetime
import glob
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from fst_analyzer import COMMON_LOANWORD_ROOTS
from src.auto_fst.guard import RESERVED_NATIVE_ROOTS
from src.auto_fst.overlay import DynamicFSTOverlay, TWO_LETTER_NATIVE_ROOTS, UNINFLECTED_BASE_WORDS
from models.domain_calibrator import DOMAIN_DISPLAY_LABELS, SUPPORTED_DOMAINS, DomainCalibrator
from models.heuristic_detector import OfflineHeuristicDetector


_TOKEN_CLEAN_RE = re.compile(r"^[а-яёәіңғүұқөһА-ЯЁӘІҢҒҮҰҚӨҺa-zA-Z]+$", re.UNICODE)


@dataclass
class SocialAdaptationMetrics:
    """Before-vs-After adaptation metrics on verified human Threads comments."""
    batches_evaluated: int
    comments_evaluated: int
    total_root_tokens: int
    oov_stems_before: int
    oov_stems_after: int
    oov_reduction_count: int
    oov_reduction_rate: float
    newly_segmented_tokens: int
    newly_recognized_occurrences: int
    fpr_before: float
    fpr_after: float
    mean_ai_prob_before: float
    mean_ai_prob_after: float
    mean_gate_before: float
    mean_gate_after: float
    delta_gate: float
    mean_morph_weight_before: float
    mean_morph_weight_after: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "batches_evaluated": self.batches_evaluated,
            "comments_evaluated": self.comments_evaluated,
            "total_root_tokens": self.total_root_tokens,
            "oov_stems_before": self.oov_stems_before,
            "oov_stems_after": self.oov_stems_after,
            "oov_reduction_count": self.oov_reduction_count,
            "oov_reduction_rate": round(float(self.oov_reduction_rate), 4),
            "newly_segmented_tokens": self.newly_segmented_tokens,
            "newly_recognized_occurrences": self.newly_recognized_occurrences,
            "fpr_before": round(float(self.fpr_before), 4),
            "fpr_after": round(float(self.fpr_after), 4),
            "mean_ai_prob_before": round(float(self.mean_ai_prob_before), 4),
            "mean_ai_prob_after": round(float(self.mean_ai_prob_after), 4),
            "mean_gate_before": round(float(self.mean_gate_before), 4),
            "mean_gate_after": round(float(self.mean_gate_after), 4),
            "delta_gate": round(float(self.delta_gate), 4),
            "mean_morph_weight_before": round(float(self.mean_morph_weight_before), 4),
            "mean_morph_weight_after": round(float(self.mean_morph_weight_after), 4),
        }


@dataclass
class ShadowBenchmarkMetrics:
    """Before-vs-After regression metrics on the Phase 4 5-Genre Cross-Domain Benchmark."""
    documents_evaluated: int
    roc_auc_before: float
    roc_auc_after: float
    fpr_at_95_tpr_before: float
    fpr_at_95_tpr_after: float
    f1_before: float
    f1_after: float
    accuracy_before: float
    accuracy_after: float
    zero_regression_verified: bool
    quarantined_stems: List[Dict[str, Any]] = field(default_factory=list)
    per_domain_after: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "documents_evaluated": self.documents_evaluated,
            "roc_auc_before": round(float(self.roc_auc_before), 4),
            "roc_auc_after": round(float(self.roc_auc_after), 4),
            "fpr_at_95_tpr_before": round(float(self.fpr_at_95_tpr_before), 4),
            "fpr_at_95_tpr_after": round(float(self.fpr_at_95_tpr_after), 4),
            "f1_before": round(float(self.f1_before), 4),
            "f1_after": round(float(self.f1_after), 4),
            "accuracy_before": round(float(self.accuracy_before), 4),
            "accuracy_after": round(float(self.accuracy_after), 4),
            "zero_regression_verified": bool(self.zero_regression_verified),
            "quarantined_stems": list(self.quarantined_stems),
            "per_domain_after": dict(self.per_domain_after),
        }


class ContinuousLearningEvaluator:
    """
    Executes automated Before-vs-After evaluation and shadow benchmark regression guarding
    for the Track 1 Continuous Learning Loop.
    """

    def __init__(
        self,
        staged_dir: str = "data/threads_staged",
        benchmark_path: str = "data/cross_domain_benchmark.json",
        lexicon_path: str = "data/discovered_lexicon.json",
        buffer_path: str = "data/sentinel_buffer.json",
        eval_output_path: str = "data/continuous_learning_eval.json",
        report_output_path: str = "docs/reports/2026-11-05-continuous-learning-evaluation-report.md",
        calibrated_threshold: float = 0.9980,
    ) -> None:
        self.staged_dir = staged_dir
        self.benchmark_path = benchmark_path
        self.lexicon_path = lexicon_path
        self.buffer_path = buffer_path
        self.eval_output_path = eval_output_path
        self.report_output_path = report_output_path
        self.calibrated_threshold = float(calibrated_threshold)
        self.calibrator = DomainCalibrator(default_threshold=self.calibrated_threshold, max_safe_fpr=0.05)

        self.base_known_roots: Set[str] = (
            {r.lower() for r in COMMON_LOANWORD_ROOTS}
            | {r.lower() for r in RESERVED_NATIVE_ROOTS}
            | {r.lower() for r in UNINFLECTED_BASE_WORDS}
            | {r.lower() for r in TWO_LETTER_NATIVE_ROOTS}
        )

    def _load_verified_comments(self) -> Tuple[int, List[Dict[str, Any]]]:
        if not os.path.isdir(self.staged_dir):
            return 0, []
        batch_files = sorted(glob.glob(os.path.join(self.staged_dir, "batch_*.json")))
        batches_count = 0
        comments: List[Dict[str, Any]] = []
        for path in batch_files:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                continue
            if not data.get("verified", False):
                continue
            batches_count += 1
            for item in data.get("items", []):
                if item.get("verified") and not item.get("discarded"):
                    text = str(item.get("text_anonymized") or item.get("text") or "").strip()
                    if text:
                        comments.append(
                            {
                                "comment_id": str(item.get("comment_id", "")),
                                "post_id": str(item.get("post_id", "")),
                                "text": text,
                            }
                        )
        return batches_count, comments

    @staticmethod
    def _extract_segmented_roots(segmented_text: str) -> List[str]:
        roots: List[str] = []
        for tok in segmented_text.split():
            cleaned = tok.strip(".,!?;:\"'()[]«»—–…#@")
            if not cleaned or (cleaned.startswith("-") and len(cleaned) > 1):
                continue
            if len(cleaned) >= 3 and _TOKEN_CLEAN_RE.match(cleaned):
                roots.append(cleaned.lower())
        return roots

    def evaluate_social_comments(
        self,
        overlay_before: DynamicFSTOverlay,
        overlay_after: DynamicFSTOverlay,
    ) -> SocialAdaptationMetrics:
        batches_count, comments = self._load_verified_comments()
        if not comments:
            return SocialAdaptationMetrics(
                batches_evaluated=batches_count,
                comments_evaluated=0,
                total_root_tokens=0,
                oov_stems_before=0,
                oov_stems_after=0,
                oov_reduction_count=0,
                oov_reduction_rate=0.0,
                newly_segmented_tokens=0,
                newly_recognized_occurrences=0,
                fpr_before=0.0,
                fpr_after=0.0,
                mean_ai_prob_before=0.0,
                mean_ai_prob_after=0.0,
                mean_gate_before=0.5,
                mean_gate_after=0.5,
                delta_gate=0.0,
                mean_morph_weight_before=0.5,
                mean_morph_weight_after=0.5,
            )

        det_before = OfflineHeuristicDetector(
            calibrated_threshold=self.calibrated_threshold,
            fst_overlay=overlay_before,
        )
        det_after = OfflineHeuristicDetector(
            calibrated_threshold=self.calibrated_threshold,
            fst_overlay=overlay_after,
        )

        known_before = self.base_known_roots | {r.lower() for r in overlay_before.custom_lexicon.keys()}
        known_after = self.base_known_roots | {r.lower() for r in overlay_after.custom_lexicon.keys()}
        promoted_set = {r.lower() for r in overlay_after.custom_lexicon.keys()} - {
            r.lower() for r in overlay_before.custom_lexicon.keys()
        }

        total_roots = 0
        oov_before = 0
        oov_after = 0
        newly_segmented = 0
        newly_recognized = 0

        probs_before: List[float] = []
        probs_after: List[float] = []
        gates_before: List[float] = []
        gates_after: List[float] = []

        for item in comments:
            txt = item["text"]
            seg_b = overlay_before.analyze_and_segment(txt)
            seg_a = overlay_after.analyze_and_segment(txt)

            roots_b = self._extract_segmented_roots(seg_b)
            roots_a = self._extract_segmented_roots(seg_a)
            total_roots += len(roots_a)

            for rb in roots_b:
                if rb not in known_before:
                    oov_before += 1
            for ra in roots_a:
                if ra not in known_after:
                    oov_after += 1
                if ra in promoted_set:
                    newly_recognized += 1

            # Count individual words whose segmentation changed between before and after
            words_raw = txt.split()
            for w in words_raw:
                if overlay_before.analyze_and_segment(w) != overlay_after.analyze_and_segment(w):
                    newly_segmented += 1

            res_b = det_before.predict_document(txt)
            res_a = det_after.predict_document(txt)
            probs_before.append(float(res_b.document_ai_probability))
            probs_after.append(float(res_a.document_ai_probability))

            gates_before.append(float(det_before.compute_dynamic_gate(txt, segmented_text=seg_b)))
            gates_after.append(float(det_after.compute_dynamic_gate(txt, segmented_text=seg_a)))

        n_comm = float(len(comments))
        fp_b = sum(1 for p in probs_before if p >= self.calibrated_threshold)
        fp_a = sum(1 for p in probs_after if p >= self.calibrated_threshold)

        mean_g_b = sum(gates_before) / n_comm
        mean_g_a = sum(gates_after) / n_comm
        delta_g = mean_g_a - mean_g_b
        oov_red = max(0, oov_before - oov_after)
        oov_rate = oov_red / float(max(1, oov_before))

        return SocialAdaptationMetrics(
            batches_evaluated=batches_count,
            comments_evaluated=len(comments),
            total_root_tokens=total_roots,
            oov_stems_before=oov_before,
            oov_stems_after=oov_after,
            oov_reduction_count=oov_red,
            oov_reduction_rate=oov_rate,
            newly_segmented_tokens=newly_segmented,
            newly_recognized_occurrences=newly_recognized,
            fpr_before=fp_b / n_comm,
            fpr_after=fp_a / n_comm,
            mean_ai_prob_before=sum(probs_before) / n_comm,
            mean_ai_prob_after=sum(probs_after) / n_comm,
            mean_gate_before=mean_g_b,
            mean_gate_after=mean_g_a,
            delta_gate=delta_g,
            mean_morph_weight_before=1.0 - mean_g_b,
            mean_morph_weight_after=1.0 - mean_g_a,
        )

    def _score_benchmark_records(
        self,
        overlay: DynamicFSTOverlay,
        records: Sequence[Dict[str, Any]],
    ) -> Tuple[List[int], List[float]]:
        det = OfflineHeuristicDetector(
            calibrated_threshold=self.calibrated_threshold,
            fst_overlay=overlay,
        )
        y_true: List[int] = []
        y_scores: List[float] = []
        for rec in records:
            y_true.append(int(rec["label"]))
            y_scores.append(float(det.predict_document(rec["text"]).document_ai_probability))
        return y_true, y_scores

    def quarantine_regressing_stems(
        self,
        candidate_roots: Dict[str, dict],
        benchmark_records: Sequence[Dict[str, Any]],
        custom_scorer: Optional[Callable[[DynamicFSTOverlay, Sequence[Dict[str, Any]]], Tuple[List[int], List[float]]]] = None,
    ) -> Tuple[Dict[str, dict], List[Dict[str, Any]]]:
        """
        Verifies candidate_roots against benchmark_records. If aggregate ROC-AUC drops or
        FPR@95%TPR / FPR@tau increases relative to the baseline overlay, isolates and
        quarantines the offending stem(s).
        """
        scorer = custom_scorer or self._score_benchmark_records

        base_overlay = DynamicFSTOverlay(auto_load_discovered=False)
        y_true_b, y_scores_b = scorer(base_overlay, benchmark_records)
        base_m = self.calibrator.evaluate_domain_predictions("aggregate", y_true_b, y_scores_b)

        full_overlay = DynamicFSTOverlay(auto_load_discovered=False)
        for r, meta in candidate_roots.items():
            full_overlay.register_root(r, meta)
        y_true_a, y_scores_a = scorer(full_overlay, benchmark_records)
        full_m = self.calibrator.evaluate_domain_predictions("aggregate", y_true_a, y_scores_a)

        has_regression = (
            full_m.roc_auc < base_m.roc_auc
            or full_m.fpr_at_95_tpr > base_m.fpr_at_95_tpr
            or full_m.fpr_at_calibrated_tau > base_m.fpr_at_calibrated_tau
        )
        if not has_regression:
            return dict(candidate_roots), []

        accepted: Dict[str, dict] = {}
        quarantined: List[Dict[str, Any]] = []

        for stem, meta in candidate_roots.items():
            test_overlay = DynamicFSTOverlay(auto_load_discovered=False)
            for k, v in accepted.items():
                test_overlay.register_root(k, v)
            test_overlay.register_root(stem, meta)

            yt, ys = scorer(test_overlay, benchmark_records)
            m = self.calibrator.evaluate_domain_predictions("aggregate", yt, ys)
            if (
                m.roc_auc < base_m.roc_auc
                or m.fpr_at_95_tpr > base_m.fpr_at_95_tpr
                or m.fpr_at_calibrated_tau > base_m.fpr_at_calibrated_tau
            ):
                quarantined.append(
                    {
                        "stem": stem,
                        "reason": (
                            f"Induced benchmark regression: ROC-AUC={m.roc_auc:.4f} (baseline {base_m.roc_auc:.4f}), "
                            f"FPR@95%TPR={m.fpr_at_95_tpr:.4f} (baseline {base_m.fpr_at_95_tpr:.4f})"
                        ),
                    }
                )
            else:
                accepted[stem] = meta

        return accepted, quarantined

    def evaluate_and_quarantine_benchmark(
        self,
        overlay_before: DynamicFSTOverlay,
        overlay_after: DynamicFSTOverlay,
        dry_run: bool = False,
        persist_quarantine: bool = True,
    ) -> ShadowBenchmarkMetrics:
        with open(self.benchmark_path, "r", encoding="utf-8") as f:
            all_records = json.load(f)

        if dry_run:
            eval_records: List[Dict[str, Any]] = []
            for dom in SUPPORTED_DOMAINS:
                dom_recs = [r for r in all_records if r.get("domain") == dom]
                h_rec = next((r for r in dom_recs if int(r.get("label", 0)) == 0), None)
                ai_rec = next((r for r in dom_recs if int(r.get("label", 0)) == 1), None)
                if h_rec:
                    eval_records.append(h_rec)
                if ai_rec:
                    eval_records.append(ai_rec)
        else:
            eval_records = list(all_records)

        y_true_b, y_scores_b = self._score_benchmark_records(overlay_before, eval_records)
        base_m = self.calibrator.evaluate_domain_predictions("aggregate", y_true_b, y_scores_b)

        accepted_roots, quarantined = self.quarantine_regressing_stems(
            overlay_after.custom_lexicon,
            eval_records,
        )

        if quarantined:
            overlay_after.custom_lexicon = accepted_roots
            overlay_after._refresh_roots()
            if persist_quarantine and not dry_run:
                overlay_after.save_to_json(self.lexicon_path)

        det_after = OfflineHeuristicDetector(
            calibrated_threshold=self.calibrated_threshold,
            fst_overlay=overlay_after,
        )
        per_domain_after: Dict[str, Dict[str, Any]] = {}
        all_yt: List[int] = []
        all_ys: List[float] = []

        for dom in SUPPORTED_DOMAINS:
            dom_recs = [r for r in eval_records if r.get("domain") == dom]
            yt = [int(r["label"]) for r in dom_recs]
            ys = [float(det_after.predict_document(r["text"]).document_ai_probability) for r in dom_recs]
            all_yt.extend(yt)
            all_ys.extend(ys)
            dm = self.calibrator.evaluate_domain_predictions(dom, yt, ys).to_dict()
            dm["genre_label"] = DOMAIN_DISPLAY_LABELS[dom]["en"]
            dm["num_records"] = len(dom_recs)
            per_domain_after[dom] = dm

        after_m = self.calibrator.evaluate_domain_predictions("aggregate", all_yt, all_ys)
        zero_reg = bool(
            after_m.roc_auc >= base_m.roc_auc
            and after_m.fpr_at_95_tpr <= base_m.fpr_at_95_tpr
            and after_m.fpr_at_calibrated_tau <= base_m.fpr_at_calibrated_tau
        )

        return ShadowBenchmarkMetrics(
            documents_evaluated=len(eval_records),
            roc_auc_before=base_m.roc_auc,
            roc_auc_after=after_m.roc_auc,
            fpr_at_95_tpr_before=base_m.fpr_at_95_tpr,
            fpr_at_95_tpr_after=after_m.fpr_at_95_tpr,
            f1_before=base_m.f1_score,
            f1_after=after_m.f1_score,
            accuracy_before=base_m.accuracy,
            accuracy_after=after_m.accuracy,
            zero_regression_verified=zero_reg,
            quarantined_stems=quarantined,
            per_domain_after=per_domain_after,
        )

    def render_markdown_report(self, eval_payload: Dict[str, Any]) -> str:
        """
        Generates a publication-ready Markdown evaluation report with LaTeX table (zero emojis).
        """
        social = eval_payload["social_adaptation"]
        bench = eval_payload["shadow_benchmark"]
        lex_summary = eval_payload["lexicon_summary"]
        tau = eval_payload["calibrated_threshold"]

        lines = [
            "# Track 1: Continuous Learning & Dynamic FST Lexicon Adaptation Report",
            "",
            "## 1. Executive Summary",
            "",
            f"- **Evaluation Timestamp:** `{eval_payload['evaluated_at']}`",
            f"- **Verified Social Batches Evaluated:** `{social['batches_evaluated']}` (`{social['comments_evaluated']}` verified human comments)",
            f"- **Promoted Novel Stems Active in Overlay:** `{lex_summary['promoted_roots_count']}` (`{', '.join(lex_summary['promoted_roots'])}`)",
            f"- **Pending Persistent Buffer Candidates:** `{lex_summary['pending_buffer_count']}`",
            f"- **Social OOV Stem Occurrences (Before -> After):** `{social['oov_stems_before']} -> {social['oov_stems_after']}` (`-{social['oov_reduction_count']}` stems, `{social['oov_reduction_rate'] * 100.0:.2f}%` reduction)",
            f"- **Dynamic Morphology Gate Shift (Delta g):** `{social['mean_gate_before']:.4f} -> {social['mean_gate_after']:.4f}` (`{social['delta_gate']:+.4f}`, increasing morphological stream weight $1 - g$ from `{social['mean_morph_weight_before']:.4f}` to `{social['mean_morph_weight_after']:.4f}`)",
            f"- **Phase 4 500-Doc Shadow Benchmark Guard:** `ROC-AUC = {bench['roc_auc_after']:.4f}`, `FPR@95%TPR = {bench['fpr_at_95_tpr_after']:.4f}`, `Zero Regression Verified = {bench['zero_regression_verified']}`",
            "",
            "---",
            "",
            "## 2. Before-vs-After Adaptation on Verified Human Social Media Comments",
            "",
            "| Metric | Before (Static FST Baseline) | After (Continuous FST Overlay) | Delta / Shift |",
            "| :--- | :---: | :---: | :---: |",
            f"| Verified Human Comments ($N$) | {social['comments_evaluated']} | {social['comments_evaluated']} | 0 |",
            f"| OOV Stem Occurrences | {social['oov_stems_before']} | {social['oov_stems_after']} | -{social['oov_reduction_count']} (-{social['oov_reduction_rate'] * 100.0:.2f}%) |",
            f"| Newly Recognized Stem Occurrences | 0 | {social['newly_recognized_occurrences']} | +{social['newly_recognized_occurrences']} |",
            f"| Newly Segmented Surface Tokens | 0 | {social['newly_segmented_tokens']} | +{social['newly_segmented_tokens']} |",
            f"| Human False-Positive Rate ($\\tau = {tau:.4f}$) | {social['fpr_before']:.4f} | {social['fpr_after']:.4f} | {social['fpr_after'] - social['fpr_before']:+.4f} |",
            f"| Mean Context Gate Weight ($g$) | {social['mean_gate_before']:.4f} | {social['mean_gate_after']:.4f} | {social['delta_gate']:+.4f} |",
            f"| Mean Morphological Stream Weight ($1 - g$) | {social['mean_morph_weight_before']:.4f} | {social['mean_morph_weight_after']:.4f} | {social['mean_morph_weight_after'] - social['mean_morph_weight_before']:+.4f} |",
            "",
            "---",
            "",
            "## 3. Phase 4 5-Genre Cross-Domain Shadow Benchmark Verification",
            "",
            "| Domain Key | Genre Name | N | ROC-AUC (After) | FPR@95%TPR (After) | Macro-F1 (After) | Accuracy (After) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]

        for dom in SUPPORTED_DOMAINS:
            dm = bench["per_domain_after"].get(dom, {})
            lines.append(
                f"| `{dom}` | {dm.get('genre_label', dom)} | {dm.get('num_records', 0)} | "
                f"{dm.get('roc_auc', 0.0):.4f} | {dm.get('fpr_at_95_tpr', 0.0):.4f} | "
                f"{dm.get('f1_score', 0.0):.4f} | {dm.get('accuracy', 0.0):.4f} |"
            )

        lines.extend(
            [
                f"| **Aggregate** | **All 5 Genres** | **{bench['documents_evaluated']}** | "
                f"**{bench['roc_auc_after']:.4f}** | **{bench['fpr_at_95_tpr_after']:.4f}** | "
                f"**{bench['f1_after']:.4f}** | **{bench['accuracy_after']:.4f}** |",
                "",
                "---",
                "",
                "## 4. Promoted Discovered Lexicon Inventory",
                "",
                "| Canonical Root | Vowel Harmony | Coda Class | Promotion Rule | Distinct Posts | Observed Affixes |",
                "| :--- | :---: | :---: | :--- | :---: | :--- |",
            ]
        )

        for root, meta in sorted(lex_summary.get("roots_detail", {}).items()):
            aff_str = ", ".join(f"-{a.lstrip('-')}" for a in meta.get("observed_affixes", []))
            lines.append(
                f"| `{root}` | {meta.get('harmony', 'hard')} | {meta.get('coda', 'voiced')} | "
                f"`{meta.get('promotion_rule', 'cross_post_recurrence')}` | "
                f"{meta.get('distinct_posts', 1)} | `{aff_str}` |"
            )

        lines.extend(
            [
                "",
                "---",
                "",
                "## 5. LaTeX Table for Thesis & Manuscript Inclusion",
                "",
                "```latex",
                "\\begin{table}[htbp]",
                "\\centering",
                "\\caption{Before-vs-After Continuous FST Lexicon Adaptation on Live Kazakh Threads Comments and 500-Document Shadow Benchmark ($\\tau = 0.9980$).}",
                "\\label{tab:continuous_learning_before_after}",
                "\\begin{tabular}{lccc}",
                "\\hline",
                "\\textbf{Evaluation Dimension / Metric} & \\textbf{Before (Static FST)} & \\textbf{After (Auto-FST Loop)} & \\textbf{$\\Delta$ Shift} \\\\",
                "\\hline",
                f"Social OOV Stem Occurrences ($N={social['comments_evaluated']}$) & {social['oov_stems_before']} & {social['oov_stems_after']} & -{social['oov_reduction_count']} (-{social['oov_reduction_rate'] * 100.0:.1f}\\%) \\\\",
                f"Newly Recognized Stem Occurrences & 0 & {social['newly_recognized_occurrences']} & +{social['newly_recognized_occurrences']} \\\\",
                f"Newly Segmented Surface Tokens & 0 & {social['newly_segmented_tokens']} & +{social['newly_segmented_tokens']} \\\\",
                f"Mean Context Gate Weight ($g$) & {social['mean_gate_before']:.4f} & {social['mean_gate_after']:.4f} & {social['delta_gate']:+.4f} \\\\",
                f"Mean Morphological Stream Weight ($1 - g$) & {social['mean_morph_weight_before']:.4f} & {social['mean_morph_weight_after']:.4f} & {social['mean_morph_weight_after'] - social['mean_morph_weight_before']:+.4f} \\\\",
                f"Social Human FPR ($\\tau = {tau:.4f}$) & {social['fpr_before']:.4f} & {social['fpr_after']:.4f} & {social['fpr_after'] - social['fpr_before']:+.4f} \\\\",
                f"5-Genre Benchmark ROC-AUC ($N={bench['documents_evaluated']}$) & {bench['roc_auc_before']:.4f} & {bench['roc_auc_after']:.4f} & {bench['roc_auc_after'] - bench['roc_auc_before']:+.4f} \\\\",
                f"5-Genre Benchmark FPR@95\\%TPR & {bench['fpr_at_95_tpr_before']:.4f} & {bench['fpr_at_95_tpr_after']:.4f} & {bench['fpr_at_95_tpr_after'] - bench['fpr_at_95_tpr_before']:+.4f} \\\\",
                "\\hline",
                "\\end{tabular}",
                "\\end{table}",
                "```",
                "",
            ]
        )

        return "\n".join(lines)

    @staticmethod
    def _write_file_atomic(target_path: str, content: str) -> None:
        target_dir = os.path.dirname(os.path.abspath(target_path))
        os.makedirs(target_dir, exist_ok=True)
        tmp_fd, tmp_path = tempfile.mkstemp(dir=target_dir, prefix="eval_out_", suffix=".tmp")
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                f.write(content)
            os.replace(tmp_path, target_path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def run_evaluation(
        self,
        dry_run_benchmark: bool = False,
        persist_outputs: bool = True,
    ) -> Dict[str, Any]:
        """
        Executes full Before-vs-After evaluation and writes JSON + Markdown artifacts.
        """
        overlay_before = DynamicFSTOverlay(
            lexicon_path=self.lexicon_path,
            auto_load_discovered=False,
        )
        overlay_after = DynamicFSTOverlay(
            lexicon_path=self.lexicon_path,
            auto_load_discovered=True,
        )

        # 1. Shadow benchmark evaluation & regression quarantine first
        bench_metrics = self.evaluate_and_quarantine_benchmark(
            overlay_before=overlay_before,
            overlay_after=overlay_after,
            dry_run=dry_run_benchmark,
            persist_quarantine=persist_outputs,
        )

        # 2. Social media Before-vs-After evaluation using verified roots
        social_metrics = self.evaluate_social_comments(
            overlay_before=overlay_before,
            overlay_after=overlay_after,
        )

        pending_buffer_count = 0
        if os.path.isfile(self.buffer_path):
            try:
                with open(self.buffer_path, "r", encoding="utf-8") as f:
                    buf_data = json.load(f)
                pending_buffer_count = int(buf_data.get("pending_count", len(buf_data.get("candidates", {}))))
            except Exception:
                pending_buffer_count = 0

        payload: Dict[str, Any] = {
            "evaluated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "calibrated_threshold": round(self.calibrated_threshold, 4),
            "lexicon_summary": {
                "promoted_roots_count": len(overlay_after.custom_lexicon),
                "promoted_roots": sorted(list(overlay_after.custom_lexicon.keys())),
                "pending_buffer_count": pending_buffer_count,
                "roots_detail": overlay_after.custom_lexicon,
            },
            "social_adaptation": social_metrics.to_dict(),
            "shadow_benchmark": bench_metrics.to_dict(),
        }

        if persist_outputs:
            self._write_file_atomic(
                self.eval_output_path,
                json.dumps(payload, ensure_ascii=False, indent=2),
            )
            report_md = self.render_markdown_report(payload)
            self._write_file_atomic(self.report_output_path, report_md)

        return payload
```

- [ ] **Step 4: Run `pytest` to verify Task 4 passes**

Run:
```powershell
Set-Location "c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection"; $env:PYTHONIOENCODING="utf-8"; C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_continuous_learning_loop.py -v
```
Expected: PASS.

- [ ] **Step 5: Commit Task 4**

```powershell
git add models/continuous_evaluator.py tests/test_continuous_learning_loop.py
git commit -m "feat(evaluator): implement ContinuousLearningEvaluator with shadow benchmark quarantine"
```

---

### Task 5: Unified Continuous Learning CLI Runner & End-to-End Integration (`scripts/run_continuous_learning.py`)

**Files:**
- Create: `scripts/run_continuous_learning.py`
- Test: `tests/test_continuous_learning_loop.py`

**Interfaces:**
- Consumes: `AutoFSTSentinel`, `ContinuousLearningEvaluator`
- Produces:
  - `run_continuous_learning_pipeline(staged_dir, benchmark_path, lexicon_path, buffer_path, audit_path, eval_output_path, report_output_path, min_posts, min_affixes, dry_run) -> Dict[str, Any]`
  - CLI entrypoint `main(argv)`

- [x] **Step 1: Add failing end-to-end CLI test for Task 5 in `tests/test_continuous_learning_loop.py`**

Append `TestTask5ContinuousLearningCLIRunner` to `tests/test_continuous_learning_loop.py`:

```python
from scripts.run_continuous_learning import run_continuous_learning_pipeline


class TestTask5ContinuousLearningCLIRunner(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.lexicon_path = os.path.join(self.tmpdir.name, "discovered_lexicon.json")
        self.buffer_path = os.path.join(self.tmpdir.name, "sentinel_buffer.json")
        self.audit_path = os.path.join(self.tmpdir.name, "sentinel_audit.json")
        self.eval_path = os.path.join(self.tmpdir.name, "continuous_learning_eval.json")
        self.report_path = os.path.join(self.tmpdir.name, "report.md")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_end_to_end_pipeline_on_real_staged_batches(self):
        real_staged_dir = os.path.join(PROJECT_ROOT, "data", "threads_staged")
        real_benchmark_path = os.path.join(PROJECT_ROOT, "data", "cross_domain_benchmark.json")

        summary = run_continuous_learning_pipeline(
            staged_dir=real_staged_dir,
            benchmark_path=real_benchmark_path,
            lexicon_path=self.lexicon_path,
            buffer_path=self.buffer_path,
            audit_path=self.audit_path,
            eval_output_path=self.eval_path,
            report_output_path=self.report_path,
            dry_run_benchmark=True,
        )

        self.assertEqual(summary["sentinel_stats"]["batches_processed"], 2)
        self.assertEqual(summary["sentinel_stats"]["comments_scored"], 29)
        self.assertGreaterEqual(len(summary["sentinel_stats"]["promoted_stems"]), 8)
        self.assertGreaterEqual(summary["sentinel_stats"]["pending_buffer_size"], 70)

        self.assertTrue(os.path.isfile(self.lexicon_path))
        self.assertTrue(os.path.isfile(self.buffer_path))
        self.assertTrue(os.path.isfile(self.eval_path))
        self.assertTrue(os.path.isfile(self.report_path))

        eval_res = summary["evaluation"]
        self.assertTrue(eval_res["shadow_benchmark"]["zero_regression_verified"])
        self.assertEqual(eval_res["shadow_benchmark"]["roc_auc_after"], 1.0)
        self.assertEqual(eval_res["shadow_benchmark"]["fpr_at_95_tpr_after"], 0.0)
        self.assertLess(eval_res["social_adaptation"]["delta_gate"], 0.0)
```

- [x] **Step 2: Run `pytest` to verify the new test fails**

Run:
```powershell
Set-Location "c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection"; $env:PYTHONIOENCODING="utf-8"; C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_continuous_learning_loop.py -v
```
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.run_continuous_learning'`.

- [x] **Step 3: Implement `scripts/run_continuous_learning.py`**

Create `scripts/run_continuous_learning.py`:

```python
# -*- coding: utf-8 -*-
"""
scripts/run_continuous_learning.py: Unified CLI runner for Track 1 Continuous Learning Loop.

Consolidates:
  1. Verified staged batch replay (data/threads_staged/batch_*.json)
  2. Persistent candidate root buffer serialization (data/sentinel_buffer.json)
  3. High-confidence morphophonological root promotion (data/discovered_lexicon.json)
  4. Before-vs-After social media evaluation & Phase 4 500-doc shadow benchmark regression guard
  5. Audit JSON (data/continuous_learning_eval.json) and LaTeX/Markdown report generation
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, Optional, Sequence

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.continuous_evaluator import ContinuousLearningEvaluator
from models.fst_sentinel import AutoFSTSentinel


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Track 1 Automated Continuous Learning Loop and Before-vs-After Evaluation."
    )
    parser.add_argument(
        "--staged-dir",
        type=str,
        default="data/threads_staged",
        help="Directory containing verified staged Threads batches (default: data/threads_staged).",
    )
    parser.add_argument(
        "--benchmark-path",
        type=str,
        default="data/cross_domain_benchmark.json",
        help="Path to Phase 4 500-doc cross-domain benchmark JSON.",
    )
    parser.add_argument(
        "--lexicon-path",
        type=str,
        default="data/discovered_lexicon.json",
        help="Path to discovered FST lexicon JSON (default: data/discovered_lexicon.json).",
    )
    parser.add_argument(
        "--buffer-path",
        type=str,
        default="data/sentinel_buffer.json",
        help="Path to persistent candidate buffer JSON (default: data/sentinel_buffer.json).",
    )
    parser.add_argument(
        "--audit-path",
        type=str,
        default="data/sentinel_audit.json",
        help="Path to sentinel audit log JSON (default: data/sentinel_audit.json).",
    )
    parser.add_argument(
        "--eval-output",
        type=str,
        default="data/continuous_learning_eval.json",
        help="Destination path for Before-vs-After evaluation JSON.",
    )
    parser.add_argument(
        "--report-output",
        type=str,
        default="docs/reports/2026-11-05-continuous-learning-evaluation-report.md",
        help="Destination path for publication Markdown/LaTeX report.",
    )
    parser.add_argument(
        "--min-posts",
        type=int,
        default=3,
        help="Minimum distinct posts for standard cross-post promotion (default: 3).",
    )
    parser.add_argument(
        "--min-affixes",
        type=int,
        default=2,
        help="Minimum distinct affixes for standard cross-post promotion (default: 2).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run pipeline in dry-run mode without mutating disk files.",
    )
    return parser.parse_args(argv)


def run_continuous_learning_pipeline(
    staged_dir: str = "data/threads_staged",
    benchmark_path: str = "data/cross_domain_benchmark.json",
    lexicon_path: str = "data/discovered_lexicon.json",
    buffer_path: str = "data/sentinel_buffer.json",
    audit_path: str = "data/sentinel_audit.json",
    eval_output_path: str = "data/continuous_learning_eval.json",
    report_output_path: str = "docs/reports/2026-11-05-continuous-learning-evaluation-report.md",
    min_posts: int = 3,
    min_affixes: int = 2,
    dry_run: bool = False,
    dry_run_benchmark: bool = False,
) -> Dict[str, Any]:
    """
    Executes the complete continuous learning loop:
      1. Replays verified batches in staged_dir through AutoFSTSentinel.
      2. Persists candidate buffer and promoted roots.
      3. Runs Before-vs-After social evaluation and 500-doc shadow benchmark verification.
    """
    sentinel = AutoFSTSentinel(
        lexicon_path=lexicon_path,
        audit_path=audit_path,
        buffer_path=buffer_path,
        min_distinct_posts=min_posts,
        min_distinct_affixes=min_affixes,
        dry_run=dry_run,
    )
    sentinel_stats = sentinel.replay_staged_batches(staged_dir=staged_dir, force_replay=True)

    evaluator = ContinuousLearningEvaluator(
        staged_dir=staged_dir,
        benchmark_path=benchmark_path,
        lexicon_path=lexicon_path,
        buffer_path=buffer_path,
        eval_output_path=eval_output_path,
        report_output_path=report_output_path,
    )
    eval_payload = evaluator.run_evaluation(
        dry_run_benchmark=dry_run or dry_run_benchmark,
        persist_outputs=not dry_run,
    )

    return {
        "sentinel_stats": sentinel_stats.to_dict(),
        "evaluation": eval_payload,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    result = run_continuous_learning_pipeline(
        staged_dir=args.staged_dir,
        benchmark_path=args.benchmark_path,
        lexicon_path=args.lexicon_path,
        buffer_path=args.buffer_path,
        audit_path=args.audit_path,
        eval_output_path=args.eval_output,
        report_output_path=args.report_output,
        min_posts=args.min_posts,
        min_affixes=args.min_affixes,
        dry_run=args.dry_run,
    )
    st = result["sentinel_stats"]
    ev_soc = result["evaluation"]["social_adaptation"]
    ev_ben = result["evaluation"]["shadow_benchmark"]

    print("=" * 68)
    print("       TRACK 1: AUTOMATED CONTINUOUS LEARNING LOOP SUMMARY")
    print("=" * 68)
    print(f"Batches Replayed:             {st['batches_processed']}")
    print(f"Verified Comments Scored:     {st['comments_scored']}")
    print(f"AI Spam Rejected:             {st['ai_spam_rejected']}")
    print(f"Promoted Novel Stems:         {len(st['promoted_stems'])} {st['promoted_stems']}")
    print(f"Pending Buffer Candidates:    {st['pending_buffer_size']}")
    print(f"Social OOV Reduction:         {ev_soc['oov_stems_before']} -> {ev_soc['oov_stems_after']} (-{ev_soc['oov_reduction_count']})")
    print(f"Mean Dynamic Gate Shift:      {ev_soc['mean_gate_before']:.4f} -> {ev_soc['mean_gate_after']:.4f} ({ev_soc['delta_gate']:+.4f})")
    print(f"Shadow Benchmark ROC-AUC:     {ev_ben['roc_auc_after']:.4f} (Zero Regression: {ev_ben['zero_regression_verified']})")
    print(f"Shadow Benchmark FPR@95%TPR:  {ev_ben['fpr_at_95_tpr_after']:.4f}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [x] **Step 4: Run `pytest` and execute the production CLI runner to generate all artifacts**

Run:
```powershell
Set-Location "c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection"; $env:PYTHONIOENCODING="utf-8"; C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_continuous_learning_loop.py -v
```
And then run the full production continuous learning pipeline on `data/threads_staged/`:
```powershell
Set-Location "c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection"; $env:PYTHONIOENCODING="utf-8"; C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe scripts/run_continuous_learning.py
```
Expected:
- `Batches Replayed: 2`, `Verified Comments Scored: 29`
- `Promoted Novel Stems: 10 ['билет', 'жиіркеніш', 'мазақ', 'ниет', 'официант', 'сөйле', 'сөйлеу', 'қайнат', 'қалдыр', 'қонақ']`
- `Pending Buffer Candidates: 80`
- `Shadow Benchmark ROC-AUC: 1.0000 (Zero Regression: True)`, `FPR@95%TPR: 0.0000`
- Artifacts generated: `data/sentinel_buffer.json`, `data/discovered_lexicon.json`, `data/continuous_learning_eval.json`, and `docs/reports/2026-11-05-continuous-learning-evaluation-report.md`.

- [x] **Step 5: Commit Task 5 and generated artifacts**

```powershell
git add scripts/run_continuous_learning.py tests/test_continuous_learning_loop.py data/sentinel_buffer.json data/discovered_lexicon.json data/sentinel_audit.json data/continuous_learning_eval.json
git add -f docs/reports/2026-11-05-continuous-learning-evaluation-report.md docs/superpowers/plans/2026-11-05-track1-continuous-learning-loop.md
git commit -m "feat(continuous-learning): add unified CLI runner and Before-vs-After evaluation report"
```
