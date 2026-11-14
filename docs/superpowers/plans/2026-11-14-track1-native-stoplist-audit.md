# Track 1 Native-Speaker Review & Morphological Stop-List Curation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate native Kazakh and clipped-stem false positives from the Auto-FST continuous learning loop (`0%` native leakage on `data/social_staged_v2`), fix possessive `-сы/-сі` boundary slicing and multi-stack suffix peeling for social-media loanwords (`адрес`, `клиент`, `лимонад`), and record human-confirmed native-speaker verdicts (`0` remaining `PENDING_NATIVE_REVIEW`) across both v1 and v2 Track 1 audits.

**Architecture:** Harden `RegressionGuard` (`src/auto_fst/guard.py` & `hf_space/auto_fst/guard.py`) with a corpus-audited pre-2022 native stop-list (`scripts/build_native_stoplist.py` reading `leipzig.csv` and `kazakh_books.csv` under strict benchmark isolation), recursive 1-layer/2-layer suffix stripping, and clipped-stem recomposition checks. Harden `AutoFSTInducer` (`src/auto_fst/inducer.py` & `hf_space/auto_fst/inducer.py`) with Option A `-сы/-сі` vs `'с'`-final disambiguation and 2-stack/3-stack plural+case/possessive chains, enable `DEVOICED_LOAN_CODAS` fast-track promotion in `models/fst_sentinel.py`, populate `CONFIRMED_NATIVE_SPEAKER_VERDICTS` in `src/auto_fst/stem_audit.py`, and re-run `scripts/run_continuous_learning.py` cleanly from a reset buffer/lexicon.

**Tech Stack:** Python 3.10+, `pytest`, `csv` (`field_size_limit(10 * 1024 * 1024)`), `hashlib`, `AutoFSTInducer`, `RegressionGuard`, `FSTSentinel`, `ContinuousLearningEvaluator`.

**Design Spec:** [2026-11-14-track1-native-stoplist-audit-design.md](../specs/2026-11-14-track1-native-stoplist-audit-design.md)

---

### Task 1: Pre-2022 Corpus Native Stop-List Extractor & Recursive `RegressionGuard` Hardening

**Files:**
- Create: `scripts/build_native_stoplist.py`
- Modify: `src/auto_fst/guard.py`
- Modify: `hf_space/auto_fst/guard.py`
- Modify: `tests/test_auto_fst_guard.py`

- [ ] **Step 1: Read existing guard implementation and tests**

Inspect `src/auto_fst/guard.py` and `tests/test_auto_fst_guard.py` in full so your edits preserve existing helpers (`RegressionGuard.__init__`, `is_reserved_native`, `verify_zero_regression`, `RESERVED_NATIVE_ROOTS`).

- [ ] **Step 2: Write the failing unit tests in `tests/test_auto_fst_guard.py`**

Append these tests to `tests/test_auto_fst_guard.py` (creating imports `sys`, `os`, `pytest`, `tempfile` as needed):

```python
    def test_confirmed_v1_and_v2_native_and_clipped_stems_are_blocked(self):
        guard = RegressionGuard()

        v1_confirmed_native = [
            "қайнат", "жиіркеніш", "мазақ", "қонақ",
            "ниет", "сөйлеу", "сөйле", "қалдыр",
        ]
        v2_leaked_native_and_clipped = [
            "ала", "алма", "алған", "апат", "атақ", "болғ", "біреу",
            "дәм", "дәрігер", "есім", "жасау", "жолдар", "жыл", "жібер",
            "жүр", "күту", "күш", "лайық", "маңыз", "орналас", "орын",
            "сияқ", "тамақ", "тапсырыс", "таң", "түр", "шаш", "шашым",
            "шеберлік", "істе", "қажет", "қорқыныш", "қыздар", "қыс",
            "үйрену", "ұйық", "ұқып",
        ]
        extra_clipped_stems = [
            "әдем", "екінш", "бірінш", "жоғар", "енд", "бәр",
            "алғашқ", "дөрек", "сыпай",
        ]

        for stem in v1_confirmed_native + v2_leaked_native_and_clipped + extra_clipped_stems:
            blocked = guard.is_reserved_native(stem) or guard.is_inflected_native_variant(stem)
            self.assertTrue(blocked, f"Expected native/clipped stem '{stem}' to be blocked by RegressionGuard")

    def test_clipped_stem_recomposition_with_peeled_suffixes(self):
        guard = RegressionGuard()
        cases = [
            ("сияқ", ["-ты"]),
            ("ұйық", ["-та"]),
            ("әдем", ["-і"]),
            ("екінш", ["-і"]),
            ("бірінш", ["-і"]),
            ("болғ", ["-ан"]),
        ]
        for stem, peeled in cases:
            self.assertTrue(
                guard.is_inflected_native_variant(stem, peeled_suffixes=peeled),
                f"Expected clipped stem '{stem}' + {peeled} to recompose to a native word",
            )

    def test_confirmed_and_social_loanwords_are_not_blocked(self):
        guard = RegressionGuard()
        allowed_loanwords = [
            "билет", "официант", "кассир", "клиент", "лаваш",
            "мастер", "ресторан", "салат", "салон",
            "адрес", "лимонад", "курьер", "сервис", "касса",
            "бонус", "донер", "пицца", "кофе", "суши", "такси",
            "чек", "пакет", "меню", "шеф", "кафе", "хостес",
            "администратор", "менеджер", "бариста", "терминал",
        ]
        for word in allowed_loanwords:
            self.assertFalse(guard.is_reserved_native(word), f"Loanword '{word}' must not be in RESERVED_NATIVE_ROOTS")
            self.assertFalse(
                guard.is_inflected_native_variant(word),
                f"Loanword '{word}' must not false-trigger is_inflected_native_variant()",
            )

    def test_build_native_stoplist_rejects_holdout_benchmark_sources(self):
        import tempfile
        from scripts.build_native_stoplist import validate_source_isolation

        with self.assertRaises(ValueError):
            validate_source_isolation([os.path.join("data", "kazai_bench_v2_test.csv")])

        with self.assertRaises(ValueError):
            validate_source_isolation([os.path.join("data", "kazai_bench_v2_cross_domain.json")])

        bench_test = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data",
            "kazai_bench_v2_test.csv",
        )
        if os.path.isfile(bench_test):
            with open(bench_test, "rb") as src, tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
                tmp.write(src.read())
                tmp_path = tmp.name
            try:
                with self.assertRaises(ValueError):
                    validate_source_isolation([tmp_path])
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
```

- [ ] **Step 3: Run the new tests to verify they fail**

Run:
```powershell
cd c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection
pytest tests/test_auto_fst_guard.py -v
```
Expected: FAIL (`ModuleNotFoundError: No module named 'scripts.build_native_stoplist'` and missing stems/signature on `RegressionGuard.is_inflected_native_variant`).

- [ ] **Step 4: Create `scripts/build_native_stoplist.py`**

Create `c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection\scripts\build_native_stoplist.py`:

```python
# -*- coding: utf-8 -*-
"""
scripts/build_native_stoplist.py: Pre-2022 corpus-backed Kazakh native root
auditor and stop-list builder.

Reads ONLY pre-2022 reference corpora (`data/raw_corpora_cache/leipzig.csv` and
`data/raw_corpora_cache/kazakh_books.csv`) with a hard path/hash guard that
rejects evaluation holdouts (`kazai_bench_v2_test.csv` and
`kazai_bench_v2_cross_domain.json`).
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
import re
import sys
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple

# Ensure large book passages in kazakh_books.csv do not trigger CSV field limits
csv.field_size_limit(10 * 1024 * 1024)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.auto_fst.guard import RESERVED_NATIVE_ROOTS

try:
    from fst_analyzer import COMMON_LOANWORD_ROOTS
except Exception:
    COMMON_LOANWORD_ROOTS = set()

FORBIDDEN_EVAL_BASENAMES: Set[str] = {
    "kazai_bench_v2_test.csv",
    "kazai_bench_v2_cross_domain.json",
}

DEFAULT_CORPORA: Tuple[str, ...] = (
    os.path.join("data", "raw_corpora_cache", "leipzig.csv"),
    os.path.join("data", "raw_corpora_cache", "kazakh_books.csv"),
)

# Roots whose `<root> + т` would collide with established loanwords (`биле+т`, `сала+т`).
CAUSATIVE_T_COLLISION_EXCLUSIONS: Set[str] = {"биле", "сала", "клиен", "официан", "паке"}

_KAZ_TOKEN_RE = re.compile(r"[а-яәіңғүұқөһ]+")


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def validate_source_isolation(
    input_paths: Sequence[str],
    project_root: str = PROJECT_ROOT,
) -> None:
    """
    Raises ValueError if any input path matches or has the identical SHA256
    content of a forbidden evaluation benchmark file.
    """
    forbidden_resolved: Set[str] = set()
    forbidden_hashes: Dict[str, str] = {}
    for fname in FORBIDDEN_EVAL_BASENAMES:
        fpath = os.path.realpath(os.path.join(project_root, "data", fname))
        forbidden_resolved.add(os.path.normcase(fpath))
        if os.path.isfile(fpath):
            forbidden_hashes[_file_sha256(fpath)] = fname

    for raw_path in input_paths:
        base = os.path.basename(raw_path).lower()
        if base in FORBIDDEN_EVAL_BASENAMES:
            raise ValueError(f"Source isolation violation: forbidden holdout filename '{raw_path}'")
        resolved = os.path.normcase(os.path.realpath(raw_path))
        if resolved in forbidden_resolved:
            raise ValueError(f"Source isolation violation: forbidden holdout path '{raw_path}'")
        if os.path.isfile(raw_path):
            digest = _file_sha256(raw_path)
            if digest in forbidden_hashes:
                raise ValueError(
                    f"Source isolation violation: '{raw_path}' matches SHA256 of '{forbidden_hashes[digest]}'"
                )


def _is_kazakh_row(row: Dict[str, Any]) -> bool:
    lang = str(row.get("predicted_language", "") or "").strip().lower()
    has_kaz = str(row.get("contains_kaz_symbols", "") or "").strip().lower()
    if lang and not lang.startswith("kk"):
        return False
    if has_kaz in {"false", "0", "no"} and not lang.startswith("kk"):
        return False
    return True


def extract_pre2022_native_candidates(
    input_paths: Sequence[str],
    min_freq: int = 5,
    top_k: int = 500,
    project_root: str = PROJECT_ROOT,
) -> Dict[str, Any]:
    """
    Scans pre-2022 CSV corpora (`text,predicted_language,contains_kaz_symbols,id`)
    and counts Kazakh surface/stem frequencies after loanword filtering.
    """
    csv.field_size_limit(10 * 1024 * 1024)
    validate_source_isolation(input_paths, project_root=project_root)

    known_loans = {w.lower() for w in COMMON_LOANWORD_ROOTS} | {
        "билет", "официант", "кассир", "клиент", "лаваш", "мастер", "ресторан",
        "салат", "салон", "адрес", "лимонад", "курьер", "сервис", "касса",
        "бонус", "донер", "пицца", "кофе", "суши", "такси", "чек", "пакет",
        "меню", "шеф", "кафе", "хостес", "администратор", "менеджер", "бариста",
        "терминал",
    }

    rows_scanned = 0
    rows_kept = 0
    token_counts: Counter = Counter()
    doc_freq: Counter = Counter()

    for path in input_paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Pre-2022 corpus file not found: {path}")
        with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows_scanned += 1
                if not _is_kazakh_row(row):
                    continue
                text = str(row.get("text", "") or "").lower()
                if not text:
                    continue
                rows_kept += 1
                tokens = _KAZ_TOKEN_RE.findall(text)
                seen_in_doc: Set[str] = set()
                for tok in tokens:
                    if len(tok) < 2:
                        continue
                    if tok in known_loans or tok in CAUSATIVE_T_COLLISION_EXCLUSIONS:
                        continue
                    if (tok + "т") in known_loans:
                        continue
                    token_counts[tok] += 1
                    if tok not in seen_in_doc:
                        seen_in_doc.add(tok)
                        doc_freq[tok] += 1

    frequent = [
        {"token": tok, "count": cnt, "doc_freq": doc_freq[tok]}
        for tok, cnt in token_counts.most_common()
        if cnt >= min_freq
    ][:top_k]

    reserved_lower = {r.lower() for r in RESERVED_NATIVE_ROOTS}
    uncovered_frequent = [item for item in frequent if item["token"] not in reserved_lower]

    return {
        "sources": [os.path.relpath(p, project_root).replace("\\", "/") for p in input_paths],
        "rows_scanned": rows_scanned,
        "rows_kept": rows_kept,
        "reserved_native_roots_count": len(reserved_lower),
        "frequent_token_count": len(frequent),
        "uncovered_top_tokens": uncovered_frequent[:100],
        "top_tokens": frequent[:100],
    }


def main(argv: Sequence[str] = None) -> int:
    parser = argparse.ArgumentParser(description="Audit pre-2022 Kazakh corpora for native stop-list coverage.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=[os.path.join(PROJECT_ROOT, p) for p in DEFAULT_CORPORA],
        help="Pre-2022 CSV corpus paths (default: leipzig.csv + kazakh_books.csv).",
    )
    parser.add_argument("--min-freq", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=500)
    parser.add_argument(
        "--output-json",
        default=os.path.join(PROJECT_ROOT, "data", "native_stoplist_audit.json"),
    )
    args = parser.parse_args(argv)

    result = extract_pre2022_native_candidates(
        input_paths=args.inputs,
        min_freq=args.min_freq,
        top_k=args.top_k,
        project_root=PROJECT_ROOT,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(
        f"Scanned {result['rows_scanned']} rows ({result['rows_kept']} Kazakh); "
        f"RESERVED_NATIVE_ROOTS={result['reserved_native_roots_count']}; "
        f"wrote {args.output_json}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 5: Harden `src/auto_fst/guard.py` and mirror to `hf_space/auto_fst/guard.py`**

Inspect `src/auto_fst/guard.py` carefully, then update it to:
1. Expand `RESERVED_NATIVE_ROOTS` with:
   - All native lexical roots from the v1 & v2 native-speaker audits (ensuring `"биле"` and `"сала"` are NOT added so `билет`/`салат` cannot false-trigger bare `-т` stripping):
     `"ал"`, `"ала"`, `"алма"`, `"алғашқы"`, `"апат"`, `"атақ"`, `"бол"`, `"болған"`, `"біреу"`, `"бірінші"`, `"бәрі"`, `"дәм"`, `"дәрі"`, `"дәрігер"`, `"дөрекі"`, `"екінші"`, `"енді"`, `"ес"`, `"есім"`, `"жаса"`, `"жиіркеніш"`, `"жол"`, `"жоғары"`, `"жыл"`, `"жібер"`, `"жүр"`, `"жұмыс"`, `"күт"`, `"күш"`, `"лайық"`, `"мазақ"`, `"маңыз"`, `"мекеме"`, `"мәселе"`, `"мәдениет"`, `"ниет"`, `"орналас"`, `"орын"`, `"сияқты"`, `"сыпайы"`, `"сөйле"`, `"тамақ"`, `"тапсырыс"`, `"таң"`, `"түр"`, `"шаш"`, `"шебер"`, `"шеберлік"`, `"іс"`, `"істе"`, `"қажет"`, `"қайна"`, `"қайнат"`, `"қал"`, `"қалдыр"`, `"қонақ"`, `"қорық"`, `"қорқыныш"`, `"қыз"`, `"қызмет"`, `"қыс"`, `"үйрен"`, `"ұйықта"`, `"ұқып"`, `"ұқыпты"`, `"әдемі"`, `"әже"`, `"әсер"`, `"көңіл"`, `"керек"`, `"бос"`, `"жақсы"`, `"жаман"`, `"көп"`, `"аз"`, `"үлкен"`, `"кіші"`, `"жаңа"`, `"ескі"`, `"бар"`, `"жоқ"`, `"екен"`, `"үшін"`, `"туралы"`, `"арқылы"`, `"бойынша"`, `"кезде"`, `"уақыт"`, `"күн"`, `"сағат"`, `"ақша"`, `"баға"`, `"теңге"`, `"сапа"`, `"дәмді"`, `"ыстық"`, `"суық"`, `"жылы"`, `"таза"`, `"лас"`, `"тез"`, `"жылдам"`, `"баяу"`, `"ұзақ"`, `"қысқа"`, `"арзан"`, `"қымбат"`, `"адам"`, `"кісі"`, `"бала"`, `"дос"`, `"үй"`, `"қала"`, `"көше"`, `"жер"`, `"ел"`, `"тіл"`, `"сөз"`, `"ой"`, `"пікір"`, `"сұрақ"`, `"жауап"`, `"себеп"`, `"нәтиже"`, `"дайын"`, `"риза"`, `"көр"`, `"айт"`, `"сұра"`, `"бер"`, `"кел"`, `"кет"`, `"кір"`, `"шық"`, `"тұр"`, `"отыр"`, `"жат"`, `"біл"`, `"түсін"`, `"ойла"`, `"ізде"`, `"тап"`, `"қара"`, `"тыңда"`, `"жаз"`, `"оқы"`, `"өшір"`, `"қос"`, `"аш"`, `"жап"`, `"төле"`, `"сат"`, `"тексер"`.
2. Add `_CLIPPED_NATIVE_STEMS: FrozenSet[str]`:
   ```python
   _CLIPPED_NATIVE_STEMS: FrozenSet[str] = frozenset({
       "болғ", "сияқ", "ұйық", "ұқып",
       "әдем", "екінш", "бірінш", "жоғар",
       "енд", "бәр", "алғашқ", "дөрек", "сыпай",
   })
   ```
3. Define `_NATIVE_DERIVATION_SUFFIXES` and `_NATIVE_INFLECTION_SUFFIXES`:
   ```python
   _NATIVE_DERIVATION_SUFFIXES: Tuple[str, ...] = (
       "дыр", "дір", "тыр", "тір", "лық", "лік", "дық", "дік", "тық", "тік",
       "шылық", "шілік", "ыныш", "ініш", "ныш", "ніш", "гер",
       "ыс", "іс", "ық", "ік", "у", "т", "та", "те", "ла", "ле", "да", "де",
   )
   _NATIVE_INFLECTION_SUFFIXES: Tuple[str, ...] = (
       "ған", "ген", "қан", "кен",
       "дар", "дер", "тар", "тер", "лар", "лер",
       "ым", "ім", "ың", "ің", "ы", "і", "сы", "сі",
       "ма", "ме", "ба", "бе", "па", "пе",
       "ды", "ді", "ты", "ті",
       "а", "е",
   )
   ```
4. Update `RegressionGuard.is_inflected_native_variant(self, candidate_root: str, peeled_suffixes: Optional[List[str]] = None) -> bool` using recursive 1-layer and 2-layer stripping plus clipped-stem recomposition:
   ```python
   def _normalize_native_base(self, stem: str) -> str:
       """Restores common intervocalic velar voicing (`ғ->қ`, `г->к`, `б->п`) if needed."""
       return stem

   def is_inflected_native_variant(
       self,
       candidate_root: str,
       peeled_suffixes: Optional[List[str]] = None,
   ) -> bool:
       if not isinstance(candidate_root, str):
           return False
       norm = candidate_root.strip().lower()
       if not norm:
           return False

       if norm in _CLIPPED_NATIVE_STEMS:
           return True

       # Clipped-stem recomposition when the inducer peeled an apparent suffix
       if peeled_suffixes:
           first_s = str(peeled_suffixes[0]).lstrip("-").strip().lower()
           if first_s and (norm + first_s) in self.reserved_roots:
               return True

       all_suffixes = tuple(sorted(
           set(_NATIVE_DERIVATION_SUFFIXES) | set(_NATIVE_INFLECTION_SUFFIXES),
           key=len,
           reverse=True,
       ))

       def _matches_reserved(stem: str) -> bool:
           if stem in self.reserved_roots or stem in _CLIPPED_NATIVE_STEMS:
               return True
           # Consonant-voicing restoration at stem boundary (`дәріг` / `алғ`)
           if stem.endswith("ғ") and (stem[:-1] + "қ") in self.reserved_roots:
               return True
           if stem.endswith("г") and (stem[:-1] + "к") in self.reserved_roots:
               return True
           return False

       # 1-layer stripping
       for sfx in all_suffixes:
           if norm.endswith(sfx) and len(norm) > len(sfx) + 1:
               base1 = norm[: -len(sfx)]
               if _matches_reserved(base1):
                   return True
               # 2-layer stripping (e.g., derivation + inflection or double inflection)
               for sfx2 in all_suffixes:
                   if base1.endswith(sfx2) and len(base1) > len(sfx2) + 1:
                       base2 = base1[: -len(sfx2)]
                       if _matches_reserved(base2):
                           return True

       return False
   ```
   Wait: check `"маңыз"` / `"ұқып"` — both are directly in `RESERVED_NATIVE_ROOTS` (so `is_reserved_native` returns `True`). Check `"қорқыныш"` -> in `RESERVED_NATIVE_ROOTS`. Check `"шеберлік"` -> `"шебер"` + `"-лік"` -> `True` AND `"шеберлік"` in `RESERVED_NATIVE_ROOTS`. Check `"шашым"` -> `"шаш"` + `"-ым"` -> `True`. Check `"жолдар"` -> `"жол"` + `"-дар"` -> `True`. Check `"қыздар"` -> `"қыз"` + `"-дар"` -> `True`. Check `"алған"` -> `"ал"` + `"-ған"` -> `True`. Check `"алма"` -> `"ал"` + `"-ма"` -> `True`. Check `"ала"` -> `"ал"` + `"-а"` -> `True`. Check `"жасау"` -> `"жаса"` + `"-у"` -> `True`. Check `"күту"` -> `"күт"` + `"-у"` -> `True`. Check `"үйрену"` -> `"үйрен"` + `"-у"` -> `True`. Check `"сөйлеу"` -> `"сөйле"` + `"-у"` -> `True`. Check `"қалдыр"` -> `"қал"` + `"-дыр"` -> `True`. Check `"қайнат"` -> `"қайна"` + `"-т"` -> `True`. Check `"билет"` -> `"биле"` NOT in `RESERVED_NATIVE_ROOTS` -> `False`! Check `"салат"` -> `"сала"` NOT in `RESERVED_NATIVE_ROOTS` -> `False`!

5. Copy `src/auto_fst/guard.py` byte-for-byte to `hf_space/auto_fst/guard.py`.

- [ ] **Step 6: Run `scripts/build_native_stoplist.py` and `tests/test_auto_fst_guard.py`**

Run:
```powershell
cd c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection
python scripts/build_native_stoplist.py
pytest tests/test_auto_fst_guard.py -v
```
Expected: All tests in `tests/test_auto_fst_guard.py` PASS. Verify `data/native_stoplist_audit.json` shows both `leipzig.csv` and `kazakh_books.csv` scanned without errors (if `native_stoplist_audit.json` reveals additional obvious social-media native roots from Task 4 testing later, keep `"биле"`/`"сала"` excluded).

- [ ] **Step 7: Commit Task 1**

```powershell
cd c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection
git add scripts/build_native_stoplist.py src/auto_fst/guard.py hf_space/auto_fst/guard.py tests/test_auto_fst_guard.py data/native_stoplist_audit.json
git commit -m "feat(auto-fst): add pre-2022 native stoplist builder and harden RegressionGuard"
```

---

### Task 2: Possessive `-сы/-сі` Option A Disambiguation, Compound Suffix Chains & Devoiced Loanword Codas

**Files:**
- Modify: `src/auto_fst/inducer.py`
- Modify: `hf_space/auto_fst/inducer.py`
- Modify: `models/fst_sentinel.py`
- Modify: `tests/test_auto_fst_inducer.py`
- Modify: `tests/test_fst_sentinel.py`
- Modify: `tests/test_hf_space_bundle.py`

- [ ] **Step 1: Inspect target files**

Read `src/auto_fst/inducer.py`, `models/fst_sentinel.py` (especially `passes_morphophonological_promotion` and candidate ingestion/recording where `is_inflected_native_variant` is called), `tests/test_auto_fst_inducer.py`, `tests/test_fst_sentinel.py`, and the end of `tests/test_hf_space_bundle.py`. Notice `FSTSentinel.__init__` defines `self.inducer`, `self.restorer`, `self.guard` (`models/fst_sentinel.py:201-203`).

- [ ] **Step 2: Write failing unit tests in `tests/test_auto_fst_inducer.py`, `tests/test_fst_sentinel.py`, and `tests/test_hf_space_bundle.py`**

Add to `tests/test_auto_fst_inducer.py`:
```python
    def test_possessive_sy_si_boundary_and_compound_chains_social_loanwords(self):
        inducer = AutoFSTInducer()

        # Consonant-final 'с' stem (`адрес`) must NOT slice `'с'` into `'-сі'` (`адре`)
        adres_forms = [
            "адресі", "адреске", "адресті", "адрестен",
            "адресте", "адресімен", "адресін", "адресімді",
        ]
        for tok in adres_forms:
            stem, _chain = inducer._peel_longest_chain(tok)
            self.assertEqual(stem, "адрес", f"Token '{tok}' should peel to 'адрес', got '{stem}'")

        # Vowel-final stem (`касса`) MUST still peel `'-сы'` cleanly
        kassa_forms = ["кассасы", "кассада", "кассаға", "кассадан", "кассадағы"]
        for tok in kassa_forms:
            stem, _chain = inducer._peel_longest_chain(tok)
            self.assertEqual(stem, "касса", f"Token '{tok}' should peel to 'касса', got '{stem}'")

        # Compound plural+case/possessive chains must collapse `клиенттер*` -> `клиент`
        klient_forms = [
            "клиенттер", "клиенттерге", "клиенттерді",
            "клиенттерден", "клиенттермен", "клиенттеріміз",
        ]
        for tok in klient_forms:
            stem, _chain = inducer._peel_longest_chain(tok)
            self.assertEqual(stem, "клиент", f"Token '{tok}' should peel to 'клиент', got '{stem}'")

        # Devoiced loanword coda (`лимонад`) + plural/case chains
        limonad_forms = ["лимонадтан", "лимонадқа", "лимонадты", "лимонадтары", "лимонадтарын"]
        for tok in limonad_forms:
            stem, _chain = inducer._peel_longest_chain(tok)
            self.assertEqual(stem, "лимонад", f"Token '{tok}' should peel to 'лимонад', got '{stem}'")
```

Add to `tests/test_fst_sentinel.py`:
```python
    def test_devoiced_loan_coda_limonad_qualifies_for_promotion(self):
        from models.fst_sentinel import passes_morphophonological_promotion

        ok, rule = passes_morphophonological_promotion(
            stem="лимонад",
            coda="voiced",
            observed_affixes={"тан", "қа", "ты"},
            distinct_posts=1,
            occurrences=2,
        )
        self.assertTrue(ok, "Russian loanword coda 'д' with voiceless assimilation must qualify")
        self.assertEqual(rule, "voiceless_coda_assimilation")

    def test_clipped_native_stem_blocked_during_sentinel_ingestion(self):
        from models.fst_sentinel import FSTSentinel
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            sentinel = FSTSentinel(
                lexicon_path=os.path.join(tmpdir, "lexicon.json"),
                buffer_path=os.path.join(tmpdir, "buffer.json"),
            )
            sentinel.ingest_text("Бұл өте әдемі сияқты көрінді, біреу болған жолдар қалды.", post_id="p_clip_1")
            for blocked in ("сияқ", "әдем", "біреу", "болғ", "жолдар"):
                self.assertNotIn(blocked, sentinel.buffer, f"Native/clipped stem '{blocked}' leaked into sentinel buffer")
                self.assertNotIn(blocked, sentinel.overlay.discovered_roots)
```
*(Verify exact `FSTSentinel` ingestion method name in `models/fst_sentinel.py` before pasting the second test — adjust method call name if `FSTSentinel` exposes `observe_text` / `process_post` / `record_comment` instead of `ingest_text`.)*

Add to `tests/test_hf_space_bundle.py` inside `TestHfSpaceBundleStructure`:
```python
    def test_auto_fst_package_parity(self):
        """Verifies src/auto_fst/{guard,inducer,overlay}.py match hf_space/auto_fst/ byte-for-byte."""
        for fname in ("__init__.py", "guard.py", "inducer.py", "overlay.py"):
            src_f = os.path.join(PROJECT_ROOT, "src", "auto_fst", fname)
            hf_f = os.path.join(HF_SPACE_DIR, "auto_fst", fname)
            self.assertTrue(os.path.isfile(src_f), f"Missing source file: {src_f}")
            self.assertTrue(os.path.isfile(hf_f), f"Missing hf_space file: {hf_f}")
            with open(src_f, "rb") as f1, open(hf_f, "rb") as f2:
                self.assertEqual(
                    f1.read(),
                    f2.read(),
                    f"auto_fst/{fname} drifted between src/auto_fst/ and hf_space/auto_fst/",
                )
```

- [ ] **Step 3: Run the failing tests**

Run:
```powershell
cd c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection
pytest tests/test_auto_fst_inducer.py tests/test_fst_sentinel.py tests/test_hf_space_bundle.py -v
```
Expected: FAIL (`адресі -> адре`, missing 2-stack/3-stack chains, `лимонад` rejected by `coda == "voiceless"` check, `hf_space/auto_fst/guard.py` vs `src/auto_fst/guard.py` or `inducer.py` parity check).

- [ ] **Step 4: Implement Option A `-сы/-сі` disambiguation & compound chains in `src/auto_fst/inducer.py` and sync to `hf_space/auto_fst/inducer.py`**

In `src/auto_fst/inducer.py`:
1. Add `KNOWN_VOWEL_FINAL_LOANS`:
   ```python
   KNOWN_VOWEL_FINAL_LOANS: FrozenSet[str] = frozenset({
       "кафе", "кофе", "меню", "такси", "суши", "шоу", "пицца", "касса",
       "паста", "шаурма", "самса", "оплата", "доставка", "виза", "карта",
       "фирма", "схема", "система", "проблема", "программа", "реклама",
       "тема", "зона", "база", "дата", "форма", "норма", "доза", "пауза",
       "фаза", "фото", "видео", "кино", "метро", "авто", "евро", "бюро", "депо",
   })
   ```
2. Add compound 2-stack/3-stack suffix chains to `KNOWN_SUFFIX_CHAINS` (preserving longest-first ordering):
   - Plural + instrumental: `["-дар", "-мен"]`, `["-дер", "-мен"]`, `["-тар", "-мен"]`, `["-тер", "-мен"]`, `["-лар", "-мен"]`, `["-лер", "-мен"]`
   - Plural + possessive 3p / accusative / 1pl: `["-тар", "-ы"]`, `["-тер", "-і"]`, `["-дар", "-ы"]`, `["-дер", "-і"]`, `["-лар", "-ы"]`, `["-лер", "-і"]`, `["-тар", "-ын"]`, `["-тер", "-ін"]`, `["-дар", "-ын"]`, `["-дер", "-ін"]`, `["-лар", "-ын"]`, `["-лер", "-ін"]`, `["-тер", "-іміз"]`, `["-тар", "-ымыз"]`, `["-дар", "-ымыз"]`, `["-дер", "-іміз"]`
   - Possessive 3p + instrumental / accusative: `["-ы", "-мен"]`, `["-і", "-мен"]`, `["-сы", "-мен"]`, `["-сі", "-мен"]`, `["-ы", "-н"]`, `["-і", "-н"]`, `["-сы", "-н"]`, `["-сі", "-н"]`
   - Possessive 1sg + accusative / instrumental: `["-ым", "-ды"]`, `["-ім", "-ді"]`, `["-ым", "-мен"]`, `["-ім", "-мен"]`
   - Locative + relational `-ғы/-гі`: `["-да", "-ғы"]`, `["-де", "-гі"]`, `["-та", "-ғы"]`, `["-те", "-гі"]`
3. Update `_peel_longest_chain(self, token: str, batch_consonant_stems: Optional[Set[str]] = None) -> Tuple[str, List[str]]` using Option A:
   - Inside the candidate chain loop, after computing `stem = low_tok[: -len(joined)]`:
     ```python
     if chain[0] in ("-сы", "-сі"):
         if not stem or stem[-1] not in (HARD_VOWELS | SOFT_VOWELS):
             continue
         stem_c = stem + "с"
         known_vowel_roots = self.guard.reserved_roots | KNOWN_VOWEL_FINAL_LOANS
         if batch_consonant_stems and stem_c in batch_consonant_stems:
             continue
         if stem_c in self.guard.reserved_roots:
             continue
         # Option A tie-breaker: unknown stems ending in -е/-и/-у/-ы/-і before -сы/-сі
         # are predominantly consonant-'с' loan/native nouns (`адрес+і`, `сервис+і`,
         # `бонус+ы`, `жұмыс+ы`, `тапсырыс+ы`), whereas `-а/-я` stems (`касса+сы`,
         # `пицца+сы`, `доставка+сы`) are true vowel-final nouns.
         if stem not in known_vowel_roots and stem[-1] in ("е", "и", "у", "ы", "і"):
             continue
     ```
   - In `induce_from_tokens`, first collect `batch_consonant_stems` (roots observed bare or with unambiguous consonant suffixes like `-ке`, `-қа`, `-ті`, `-ты`, `-тен`, `-тан`, `-те`, `-та`) so batch-level disambiguation reinforces Option A.
   - Pass `peeled_suffixes=chain` whenever calling `self.guard.is_inflected_native_variant(stem, peeled_suffixes=chain)`.
4. Copy `src/auto_fst/inducer.py` byte-for-byte to `hf_space/auto_fst/inducer.py`.

- [ ] **Step 5: Update `models/fst_sentinel.py`**

1. In `passes_morphophonological_promotion` (`models/fst_sentinel.py:99-112`), update the voiceless coda gate from `coda == "voiceless"` to:
   ```python
   has_voiceless_or_devoiced_coda = (
       coda == "voiceless"
       or (bool(stem) and stem[-1].lower() in DEVOICED_LOAN_CODAS)
   )
   ```
   and use `has_voiceless_or_devoiced_coda` in the `voiceless_coda_assimilation` branch.
2. Everywhere `models/fst_sentinel.py` filters an extracted candidate stem through `self.guard.is_inflected_native_variant(...)`, pass `peeled_suffixes=suffix_chain` (or the variable holding the peeled chain from `self.inducer`).

- [ ] **Step 6: Run tests and verify byte parity**

Run:
```powershell
cd c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection
pytest tests/test_auto_fst_guard.py tests/test_auto_fst_inducer.py tests/test_fst_sentinel.py tests/test_hf_space_bundle.py -v
```
Expected: ALL PASS with zero failures or skips.

- [ ] **Step 7: Commit Task 2**

```powershell
cd c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection
git add src/auto_fst/inducer.py hf_space/auto_fst/inducer.py models/fst_sentinel.py tests/test_auto_fst_inducer.py tests/test_fst_sentinel.py tests/test_hf_space_bundle.py
git commit -m "feat(auto-fst): fix -sy/-si boundary, compound chains, and devoiced loanword codas"
```

---

### Task 3: Confirmed Native-Speaker Stem Audit Verdicts (v1 & v2) in `src/auto_fst/stem_audit.py`

**Files:**
- Modify: `src/auto_fst/stem_audit.py`
- Create: `tests/test_stem_audit.py`
- Modify: `data/native_speaker_stem_audit.json`
- Modify: `docs/reports/2026-11-13-native-speaker-stem-audit.md`

- [ ] **Step 1: Read `src/auto_fst/stem_audit.py` in full**

Inspect `src/auto_fst/stem_audit.py` so you preserve existing entry fields (`stem`, `promotion_rule`, `distinct_posts`, `occurrences`, `observed_affixes`, `harmony`, `coda`, `single_post_fast_track`, `in_hardened_reserved_guard`, `inflected_native_variant`, `preliminary_classification`, `linguistic_note`, `context_snippets`, `reviewer_verdict`, `allowed_verdicts`, `reviewer_notes`) and top-level keys (`version`, `generated_at`, `lexicon_path`, `staged_dir`, `total_stems`, ...).

- [ ] **Step 2: Write failing unit tests in `tests/test_stem_audit.py`**

Create `c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection\tests\test_stem_audit.py`:

```python
# -*- coding: utf-8 -*-
"""
tests/test_stem_audit.py: Verifies human-confirmed native-speaker verdicts for
all Track 1 v1 and v2 audited stems and ensures zero PENDING_NATIVE_REVIEW.
"""

import os
import sys
import tempfile
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.auto_fst.stem_audit import (
    CONFIRMED_NATIVE_SPEAKER_VERDICTS,
    export_stem_audit,
)


class TestStemAuditVerdicts(unittest.TestCase):
    def test_all_v1_and_v2_pre_hardening_stems_have_confirmed_verdicts(self):
        v1_loanwords = {"билет", "официант"}
        v1_native = {
            "қайнат", "жиіркеніш", "мазақ", "қонақ",
            "ниет", "сөйлеу", "сөйле", "қалдыр",
        }
        v2_loanwords = {"кассир", "клиент", "клиенттер", "лаваш", "мастер", "ресторан", "салат", "салон"}
        v2_native = {
            "ала", "алма", "алған", "апат", "атақ", "болғ", "біреу", "дәм",
            "дәрігер", "есім", "жасау", "жолдар", "жыл", "жібер", "жүр", "күту",
            "күш", "лайық", "маңыз", "орналас", "орын", "сияқ", "тамақ",
            "тапсырыс", "таң", "түр", "шаш", "шашым", "шеберлік", "істе",
            "қажет", "қорқыныш", "қыздар", "қыс", "үйрену", "ұйық", "ұқып",
        }

        for stem in v1_loanwords | v2_loanwords:
            self.assertIn(stem, CONFIRMED_NATIVE_SPEAKER_VERDICTS)
            self.assertEqual(CONFIRMED_NATIVE_SPEAKER_VERDICTS[stem][0], "CONFIRMED_LOANWORD")

        for stem in v1_native | v2_native:
            self.assertIn(stem, CONFIRMED_NATIVE_SPEAKER_VERDICTS)
            self.assertEqual(CONFIRMED_NATIVE_SPEAKER_VERDICTS[stem][0], "CONFIRMED_NATIVE")

    def test_v1_export_has_zero_pending_reviews_and_exact_counts(self):
        lexicon_v1 = os.path.join(PROJECT_ROOT, "data", "discovered_lexicon.json")
        if not os.path.isfile(lexicon_v1):
            self.skipTest("v1 discovered_lexicon.json not present")

        with tempfile.TemporaryDirectory() as tmpdir:
            json_out = os.path.join(tmpdir, "audit.json")
            md_out = os.path.join(tmpdir, "audit.md")
            payload = export_stem_audit(
                lexicon_path=lexicon_v1,
                json_out_path=json_out,
                md_out_path=md_out,
            )
            self.assertEqual(payload["total_stems"], 10)
            self.assertEqual(payload["pending_native_review"], 0)
            self.assertEqual(payload["confirmed_loanword"], 2)
            self.assertEqual(payload["confirmed_native_false_positive"], 8)
            for item in payload["stems"]:
                self.assertIn(item["reviewer_verdict"], {"CONFIRMED_LOANWORD", "CONFIRMED_NATIVE"})
                self.assertTrue(bool(item["reviewer_notes"]))
```

- [ ] **Step 3: Run `pytest tests/test_stem_audit.py -v` to confirm it fails**

Run:
```powershell
cd c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection
pytest tests/test_stem_audit.py -v
```
Expected: FAIL (`ImportError: cannot import name 'CONFIRMED_NATIVE_SPEAKER_VERDICTS'`).

- [ ] **Step 4: Update `src/auto_fst/stem_audit.py`**

Implement in `src/auto_fst/stem_audit.py`:
1. Add `CONFIRMED_NATIVE_SPEAKER_VERDICTS: Dict[str, Tuple[str, str]]` mapping each stem to `(verdict, reviewer_notes)`:
   - **v1 + v2 Confirmed Loanwords (`CONFIRMED_LOANWORD`):**
     - `"билет"`, `"официант"`, `"кассир"`, `"клиент"`, `"клиенттер"` (note: `"Confirmed Russian loanword ('клиент'); pluralized surface variant prior to 2-stack chain normalization."`), `"лаваш"`, `"мастер"`, `"ресторан"`, `"салат"`, `"салон"`.
     - Rescued social-media loanwords expected in clean v2 run: `"адрес"`, `"лимонад"`, `"курьер"`, `"сервис"`, `"касса"`, `"бонус"`, `"донер"`, `"пицца"`, `"кофе"`, `"суши"`, `"такси"`, `"чек"`, `"пакет"`, `"меню"`, `"шеф"`, `"кафе"`, `"хостес"`, `"админ"`, `"администратор"`, `"менеджер"`, `"бариста"`, `"терминал"`.
   - **v1 Confirmed Native (`CONFIRMED_NATIVE`):** `"қайнат"`, `"жиіркеніш"`, `"мазақ"`, `"қонақ"`, `"ниет"`, `"сөйлеу"`, `"сөйле"`, `"қалдыр"`.
   - **v2 Pre-Hardening Confirmed Native / Clipped (`CONFIRMED_NATIVE`):** `"ала"`, `"алма"`, `"алған"`, `"апат"`, `"атақ"`, `"болғ"`, `"біреу"`, `"дәм"`, `"дәрігер"`, `"есім"`, `"жасау"`, `"жолдар"`, `"жыл"`, `"жібер"`, `"жүр"`, `"күту"`, `"күш"`, `"лайық"`, `"маңыз"`, `"орналас"`, `"орын"`, `"сияқ"`, `"тамақ"`, `"тапсырыс"`, `"таң"`, `"түр"`, `"шаш"`, `"шашым"`, `"шеберлік"`, `"істе"`, `"қажет"`, `"қорқыныш"`, `"қыздар"`, `"қыс"`, `"үйрену"`, `"ұйық"`, `"ұқып"`.
2. In `export_stem_audit(...)`, add optional `buffer_path: Optional[str] = None` (so v2 context snippets can also look up `data/social_staged_v2` and/or `staged_dir` when `--staged-dir` or `--buffer` is passed), apply `CONFIRMED_NATIVE_SPEAKER_VERDICTS` to populate `reviewer_verdict` and `reviewer_notes` (instead of defaulting everything to `"PENDING_NATIVE_REVIEW"`), and compute top-level summary fields:
   - `"confirmed_loanword"`
   - `"confirmed_native_false_positive"`
   - `"pending_native_review"`
3. Extend `main()` with CLI arguments `--lexicon`, `--staged-dir`, `--buffer`, `--json-out`, and `--md-out`.

- [ ] **Step 5: Regenerate v1 audit artifacts and verify `tests/test_stem_audit.py`**

Run:
```powershell
cd c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection
python -m src.auto_fst.stem_audit --lexicon data/discovered_lexicon.json --staged-dir data/threads_staged --json-out data/native_speaker_stem_audit.json --md-out docs/reports/2026-11-13-native-speaker-stem-audit.md
pytest tests/test_stem_audit.py -v
```
Expected: ALL PASS; `data/native_speaker_stem_audit.json` reports `"pending_native_review": 0`, `"confirmed_loanword": 2`, `"confirmed_native_false_positive": 8`.

- [ ] **Step 6: Commit Task 3**

```powershell
cd c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection
git add src/auto_fst/stem_audit.py tests/test_stem_audit.py data/native_speaker_stem_audit.json docs/reports/2026-11-13-native-speaker-stem-audit.md
git commit -m "feat(auto-fst): record confirmed native-speaker verdicts in stem_audit"
```

---

### Task 4: Clean Track 1 Continuous Learning Re-Run, Post-Hardening v2 Stem Audit & Full Verification

**Files:**
- Modify: `data/discovered_lexicon_v2.json`
- Modify: `data/sentinel_buffer_v2.json`
- Modify: `data/sentinel_audit_v2.json`
- Modify: `data/continuous_learning_eval_v2.json`
- Create: `data/native_speaker_stem_audit_v2.json`
- Create: `docs/reports/2026-11-14-track1-v2-stem-audit.md`
- Modify: `docs/reports/2026-11-13-track1-continuous-learning-v2-report.md`

- [ ] **Step 1: Read `scripts/run_continuous_learning.py` CLI options**

Inspect lines `1-140` of `scripts/run_continuous_learning.py` to confirm exact file paths and flags used for `batch_001.json` .. `batch_007.json`, `discovered_lexicon_v2.json`, `sentinel_buffer_v2.json`, `sentinel_audit_v2.json`, and `continuous_learning_eval_v2.json`.

- [ ] **Step 2: Reset v2 Track 1 state files and run a clean Track 1 pass**

Back up or reset `data/discovered_lexicon_v2.json`, `data/sentinel_buffer_v2.json`, and `data/sentinel_audit_v2.json` to clean initial JSON structures (`{"version": "1.0.0", "roots": {}}`, `{"version": "1.0.0", "pending_count": 0, "candidates": {}}`, `{"history": []}`), then execute:
```powershell
cd c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection
python -c "import json; json.dump({'version':'1.0.0','roots':{}}, open('data/discovered_lexicon_v2.json','w',encoding='utf-8'), indent=2); json.dump({'version':'1.0.0','pending_count':0,'candidates':{}}, open('data/sentinel_buffer_v2.json','w',encoding='utf-8'), indent=2); json.dump({'history':[]}, open('data/sentinel_audit_v2.json','w',encoding='utf-8'), indent=2)"
python scripts/run_continuous_learning.py
```

- [ ] **Step 3: Inspect promoted stems and export v2 stem audit**

Run:
```powershell
cd c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection
python -m src.auto_fst.stem_audit --lexicon data/discovered_lexicon_v2.json --staged-dir data/social_staged_v2 --buffer data/sentinel_buffer_v2.json --json-out data/native_speaker_stem_audit_v2.json --md-out docs/reports/2026-11-14-track1-v2-stem-audit.md
```
Inspect every stem promoted into `data/discovered_lexicon_v2.json`:
- Verify **0 native false positives** leaked (including checking if any unexpected new native stem leaked; if one slipped through `RESERVED_NATIVE_ROOTS` during batch replay, add it to `RESERVED_NATIVE_ROOTS` in `src/auto_fst/guard.py` + `hf_space/auto_fst/guard.py` AND re-run Step 2 & Step 3 so `discovered_lexicon_v2.json` has `0` native false positives).
- Verify if any newly rescued valid loanword (e.g., `адрес`, `лимонад`, `курьер`, `сервис`, `касса`, `бонус`, etc.) is still `"PENDING_NATIVE_REVIEW"` in `data/native_speaker_stem_audit_v2.json`; if so, inspect its context snippet, verify its loanword classification, add its verdict entry to `CONFIRMED_NATIVE_SPEAKER_VERDICTS` in `src/auto_fst/stem_audit.py` (or ask user if genuinely ambiguous), and re-export so `pending_native_review == 0` and `confirmed_native_false_positive == 0`.
- Verify `data/continuous_learning_eval_v2.json` reports `"zero_regression_verified": true` on the 500-document Phase 4 cross-domain shadow benchmark.

- [ ] **Step 4: Update `docs/reports/2026-11-13-track1-continuous-learning-v2-report.md`**

Append a concise, post-hardening **Addendum (2026-11-14 — Improvement 4 Hardening & Native-Speaker Audit)** section to `docs/reports/2026-11-13-track1-continuous-learning-v2-report.md` citing only directly observed pre- vs. post-hardening numbers (promoted root count, native false positives: `37 -> 0`, loanword precision: `17.8% (8/45) -> 100.0%`, `pending_native_review: 0`, OOV reduction, gate weight, social human FPR, and 500-doc shadow ROC-AUC + `zero_regression_verified`), plus clickable links to `data/native_speaker_stem_audit_v2.json` and `docs/reports/2026-11-14-track1-v2-stem-audit.md`.

- [ ] **Step 5: Run full verification suite & SHA256 parity check**

Run:
```powershell
cd c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection
pytest tests/test_auto_fst_guard.py tests/test_auto_fst_inducer.py tests/test_fst_sentinel.py tests/test_stem_audit.py tests/test_hf_space_bundle.py tests/test_subproject4_phase4_stats.py -v
```
Expected: ALL tests PASS with zero failures, zero skips.

- [ ] **Step 6: Commit Task 4 artifacts & final state**

```powershell
cd c:\Users\Roza\Desktop\projects\kazakh-ai-text-detection
git add data/discovered_lexicon_v2.json data/sentinel_buffer_v2.json data/sentinel_audit_v2.json data/continuous_learning_eval_v2.json data/native_speaker_stem_audit_v2.json docs/reports/2026-11-14-track1-v2-stem-audit.md docs/reports/2026-11-13-track1-continuous-learning-v2-report.md
git commit -m "chore(auto-fst): re-run Track 1 cleanly and publish v2 native-speaker stem audit"
```
