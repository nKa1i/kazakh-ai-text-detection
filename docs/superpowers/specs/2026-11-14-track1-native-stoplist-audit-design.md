# Track 1 Native-Speaker Stem Review & Pre-2022 Morphological Stop-List Design

**Date:** 2026-11-14  
**Status:** Proposed Design Specification (Improvement 4 — Pre-Sub-Project 5)  
**Target Branch:** `main` (isolated feature worktree recommended for implementation)  

---

## 1. Objective & Scope

Improvement 4 eliminates standard native Kazakh words, inflected verb/noun variants, and clipped pseudo-stems from Track 1 continuous FST lexicon induction (`AutoFSTSentinel`), while completing the human native-speaker stem audit and restoring 100% loanword precision on clean replay.

### Global Constraints & Governance
- **Zero Data Leakage:** Offline vocabulary extraction must read strictly from pre-2022 human corpora (`data/raw_corpora_cache/leipzig.csv` and `data/raw_corpora_cache/kazakh_books.csv`) and enforce path/hash guards rejecting `data/kazai_bench_v2_test.csv` and `data/kazai_bench_v2_cross_domain.json`.
- **Zero-NumPy HF Bundle Parity:** `src/auto_fst/guard.py`, `src/auto_fst/inducer.py`, and `src/auto_fst/overlay.py` must remain pure Python and stay byte-for-byte identical (SHA256 match) with `hf_space/auto_fst/guard.py`, `hf_space/auto_fst/inducer.py`, and `hf_space/auto_fst/overlay.py`.
- **Protected Directories:** Zero edits to `thesis/chapters/`, `aist2026/`, `models/weights/`, or `hf_space/models/weights/`.
- **Clean Artifact Hygiene:** Zero decorative emojis anywhere in code, reports, or commits; never stage or commit `data/threads_staged/`.

---

## 2. Confirmed Native-Speaker Audit Verdicts

A native Kazakh speaker reviewed and confirmed the classifications across both historical Track 1 lexicons:

### 2.1 Track 1 v1 Lexicon Audit (`data/discovered_lexicon.json`, 10 Stems)
- **`CONFIRMED_LOANWORD` (2):** `билет`, `официант`
- **`CONFIRMED_NATIVE` (8):** `қайнат`, `жиіркеніш`, `мазақ`, `қонақ`, `ниет`, `сөйлеу`, `сөйле`, `қалдыр`

### 2.2 Track 1 v2 Pre-Hardening Lexicon Audit (`data/discovered_lexicon_v2.json`, 45 Stems)
- **`CONFIRMED_LOANWORD` (7 canonical loanwords + 1 pluralized form):**
  - Canonical roots (7): `кассир`, `клиент`, `лаваш`, `мастер`, `ресторан`, `салат`, `салон`
  - Pluralized form to normalize to `клиент` via 2-stack suffix peeling (1): `клиенттер`
- **`CONFIRMED_NATIVE` / Clipped Native Forms (37):**
  `ала`, `алма`, `алған`, `апат`, `атақ`, `болғ`, `біреу`, `дәм`, `дәрігер`, `есім`, `жасау`, `жолдар`, `жыл`, `жібер`, `жүр`, `күту`, `күш`, `лайық`, `маңыз`, `орналас`, `орын`, `сияқ`, `тамақ`, `тапсырыс`, `таң`, `түр`, `шаш`, `шашым`, `шеберлік`, `істе`, `қажет`, `қорқыныш`, `қыздар`, `қыс`, `үйрену`, `ұйық`, `ұқып`

---

## 3. Component 1 — Pre-2022 Corpus-Backed Native Kazakh Stop-List

**Files:** `scripts/build_native_stoplist.py` (new), `src/auto_fst/guard.py`, `hf_space/auto_fst/guard.py`

1. **Deterministic Pre-2022 Corpus Extractor (`scripts/build_native_stoplist.py`):**
   - Reads the `text` column from `data/raw_corpora_cache/leipzig.csv` and `data/raw_corpora_cache/kazakh_books.csv` (pre-2022 human Kazakh prose and news).
   - Enforces path validation and SHA256 text-overlap checks rejecting `data/kazai_bench_v2_test.csv` and `data/kazai_bench_v2_cross_domain.json`.
   - Normalizes Cyrillic Kazakh tokens (length >= 3, vowel-containing), excludes `COMMON_LOANWORD_ROOTS` (`fst_analyzer.py`) and confirmed loanwords (`билет`, `официант`, `кассир`, `лаваш`, `мастер`, `ресторан`, `салат`, `салон`, `адрес`, `лимонад`, `бармен`, `кафе`, `кофе`, `пицца`, `бургер`, `суши`, `касса`, etc.), and extracts high-frequency native base forms and stems above a reproducible corpus frequency threshold.
   - Outputs a sorted, reviewable stop-list payload or generates the expanded `RESERVED_NATIVE_ROOTS` block deterministically.

2. **Expanded `RESERVED_NATIVE_ROOTS` (`src/auto_fst/guard.py` & `hf_space/auto_fst/guard.py`):**
   - Retain all existing entries and add:
     - High-frequency pre-2022 native Kazakh roots extracted by `scripts/build_native_stoplist.py`.
     - All 37 audited native/clipped stems from v2 plus their uninflected base lemmas (`ал`, `бол`, `жаса`, `жол`, `күт`, `сияқты`, `шаш`, `қыз`, `үйрен`, `ұйықта`, `апат`, `атақ`, `біреу`, `дәм`, `дәрігер`, `есім`, `жыл`, `жібер`, `жүр`, `күш`, `лайық`, `маңыз`, `орналас`, `орын`, `тамақ`, `тапсырыс`, `таң`, `түр`, `шеберлік`, `істе`, `қажет`, `қорқыныш`, `қыс`, `ұқып`, `әдемі`, `екінші`, `бірінші`, `жоғары`, `енді`, `бәрі`, `алғашқы`, `дөрекі`, `сыпайы`).
     - Russian-keyboard un-diacritic equivalents (`қ`->`к`, `ғ`->`г`, `ң`->`н`, `ә`->`а`, `ө`->`о`, `ү`/`ұ`->`у`, `і`->`и`, `һ`->`х`) for newly added core native stems.
   - Sync `src/auto_fst/guard.py` and `hf_space/auto_fst/guard.py` to 100% byte-for-byte identity.

---

## 4. Component 2 — Recursive Inflection, Clipped-Stem & Phonotactic Guards

**Files:** `src/auto_fst/guard.py`, `hf_space/auto_fst/guard.py`, `src/auto_fst/inducer.py`, `hf_space/auto_fst/inducer.py`, `models/fst_sentinel.py`

### 4.1 Recursive Inflection & Clipped-Stem Guard (`RegressionGuard`)
Upgrade `RegressionGuard.is_inflected_native_variant(candidate_root: str, peeled_suffixes: Optional[Sequence[str]] = None) -> bool` (backward-compatible default `peeled_suffixes=None`):

1. **Recursive 2-Layer Suffix Peeling:**
   Strip up to 2 morphological layers across:
   - Plural: `лар, лер, дар, дер, тар, тер`
   - Possessive: `мыз, міз, ңыз, ңіз, сы, сі, ым, ім, ың, ің, ы, і`
   - Case: `ның, нің, дың, дің, тың, тің, дан, ден, тан, тен, мен, бен, пен, ға, ге, қа, ке, да, де, та, те, ды, ді, ты, ті, ны, ні`
   - Participle / tense: `ған, ген, қан, кен, атын, етін, йтын, йтін`
   - Verbal negation: `ма, ме, ба, бе, па, пе`
   - Causative / voice / derivational: `дыр, дір, тыр, тір, ыл, іл, ын, ін, ас, ес, лас, лес, лық, лік, дық, дік, тық, тік, т`
   - Verbal noun & converb: `у, а, е, й`
   If after 1 or 2 stripping steps (requiring remaining base >= 2 chars) the stripped base belongs to `RESERVED_NATIVE_ROOTS` or `TWO_LETTER_NATIVE_ROOTS`, return `True`. This blocks `алған`, `алма`, `ала`, `жасау`, `күту`, `үйрену`, `жолдар`, `қыздар`, `шашым`, `тағамдар`, `өздер`, `болма`, `берме`, `білме`, `келме`.

2. **Clipped Native Pseudo-Stem Recomposition Guard:**
   When `peeled_suffixes` is supplied (or via probing candidate suffix tails `["ты", "ті", "та", "те", "ы", "і", "қа", "ке", "ға", "ге", "қ", "к", "ғ", "г"]`):
   - If `candidate_root + peeled_suffix` reconstructs an entry in `RESERVED_NATIVE_ROOTS`, block the candidate (e.g., `сияқ + ты -> сияқты`, `ұйық + та -> ұйықта`, `әдем + і -> әдемі`, `екінш + і -> екінші`, `бірінш + і -> бірінші`, `жоғар + ы -> жоғары`, `енд + і -> енді`, `бәр + і -> бәрі`, `алғашқ + ы -> алғашқы`, `дөрек + і -> дөрекі`, `сыпай + ы -> сыпайы`).
   - Block clearly malformed clipped stems ending in dangling participial/adjectival clusters or trailing single vowels created by wrong boundary cuts (`болғ`, `алд`, `болд`, `келд`, `күтт`, `бард`, `дед`, `дәстүрл`, `ыңғайл`, `сапал`, `кассадағ`, `ішіндег`, `жұмы`).
   - Call `self.guard.is_inflected_native_variant(canon_stem, peeled_suffixes=cand.suffixes)` inside `AutoFSTSentinel.process_batch` and `validate_candidate`.

### 4.2 Possessive Boundary Fix & Compound Suffix Chains (`AutoFSTInducer`)
1. **Vowel-Final Constraint on `-сы/-сі`:**
   In `AutoFSTInducer.induce_stem`, chains whose first peeled suffix is `'-сы'` or `'-сі'` (`['-сы']`, `['-сі']`, `['-сы', '-на']`, `['-сі', '-не']`, `['-сы', '-н']`, `['-сі', '-н']`) are only allowed when the resulting stem ends in a vowel (`HARD_VOWELS | SOFT_VOWELS`). Consequently, consonant-final words ending in `с` (`адресі`, `жұмысы`, `тапсырысы`, `сервисі`, `бонусы`) fall through to `['-і']` / `['-ы']`, producing intact stems (`адрес`, `жұмыс`, `тапсырыс`, `сервис`, `бонус`) rather than truncated `адре` or `жұмы`.

2. **Compound Plural + Case/Possessive Chains in `KNOWN_SUFFIX_CHAINS`:**
   Add missing 2-stack and 3-stack combinations (sorted by total length descending during matching):
   - Plural + Case / Instrumental / Dative:
     `['-тар', '-мен']`, `['-тер', '-мен']`, `['-дар', '-мен']`, `['-дер', '-мен']`, `['-лар', '-мен']`, `['-лер', '-мен']`,
     `['-тар', '-ға']`, `['-тер', '-ге']`, `['-дар', '-ға']`, `['-дер', '-ге']`, `['-лар', '-ға']`, `['-лер', '-ге']`,
     `['-тар', '-дан']`, `['-тер', '-ден']`, `['-дар', '-дан']`, `['-дер', '-ден']`, `['-лар', '-дан']`, `['-лер', '-ден']`,
     `['-тар', '-дың']`, `['-тер', '-дің']`, `['-дар', '-дың']`, `['-дер', '-дің']`, `['-лар', '-дың']`, `['-лер', '-дің']`,
     `['-тар', '-ды']`, `['-тер', '-ді']`, `['-дар', '-ды']`, `['-дер', '-ді']`, `['-лар', '-ды']`, `['-лер', '-ді']`,
     `['-тар', '-да']`, `['-тер', '-де']`, `['-дар', '-да']`, `['-дер', '-де']`, `['-лар', '-да']`, `['-лер', '-де']`
   - Plural + 1st/2nd Possessive:
     `['-тар', '-ым']`, `['-тер', '-ім']`, `['-дар', '-ым']`, `['-дер', '-ім']`, `['-лар', '-ым']`, `['-лер', '-ім']`,
     `['-тар', '-ың']`, `['-тер', '-ің']`, `['-дар', '-ың']`, `['-дер', '-ің']`, `['-лар', '-ың']`, `['-лер', '-ің']`
   - Plural + Possessive + Accusative/Case:
     `['-тар', '-ы', '-н']`, `['-тер', '-і', '-н']`, `['-дар', '-ы', '-н']`, `['-дер', '-і', '-н']`, `['-лар', '-ы', '-н']`, `['-лер', '-і', '-н']`
   - Possessive + Case / Locative-Relative:
     `['-ім', '-ді']`, `['-ым', '-ды']`, `['-і', '-мен']`, `['-ы', '-мен']`, `['-і', '-н']`, `['-ы', '-н']`,
     `['-сы', '-н']`, `['-сі', '-н']`, `['-да', '-ғы']`, `['-де', '-гі']`, `['-та', '-ғы']`, `['-те', '-гі']`,
     `['-ы', '-нда', '-ғы']`, `['-і', '-нде', '-гі']`
   This ensures `клиенттермен`, `клиенттеріңіз`, `клиенттерің` peel cleanly to `клиент`; `адресімен`, `адресін`, `адресімді` peel to `адрес`; `лимонадтарын`, `лимонадтары` peel to `лимонад`; and `кассадағы` peels to `касса`.
   Ensure `src/auto_fst/inducer.py` and `hf_space/auto_fst/inducer.py` remain 100% byte-identical.

### 4.3 Devoiced Loanword Codas in Fast-Track Promotion (`models/fst_sentinel.py`)
In `passes_morphophonological_promotion`, allow stems whose final character is in `VOICELESS_CODAS` or `DEVOICED_LOAN_CODAS` (`{'б', 'в', 'г', 'д'}`) (already handled in `passes_coda_assimilation`) to qualify for `voiceless_coda_assimilation` when followed by voiceless stop onsets (`STRICT_VOICELESS_ASSIMILATION_ONSETS = {'т', 'қ', 'к', 'п'}`), allowing international loanwords with final devoiced stops (such as `лимонад` in `лимонадтары`/`лимонадтарын` or `тренд` in `трендтер`) to be promoted cleanly.

---

## 5. Component 3 — Native-Speaker Stem Audit Verdicts

**Files:** `src/auto_fst/stem_audit.py`, `data/native_speaker_stem_audit.json`, `data/native_speaker_stem_audit_v2.json`, `docs/reports/2026-11-13-native-speaker-stem-audit.md`, `docs/reports/2026-11-14-track1-v2-stem-audit.md`

1. Update `src/auto_fst/stem_audit.py` to accept optional confirmed reviewer verdicts (`CONFIRMED_NATIVE`, `CONFIRMED_LOANWORD`) via a structured verdict mapping and reviewer metadata while continuing to default unknown/unaudited stems to `PENDING_NATIVE_REVIEW`.
2. Record all confirmed human verdicts for the 10-stem v1 audit in `data/native_speaker_stem_audit.json` and `docs/reports/2026-11-13-native-speaker-stem-audit.md` (0 remaining `PENDING_NATIVE_REVIEW`: 2 `CONFIRMED_LOANWORD`, 8 `CONFIRMED_NATIVE`).
3. Audit both the pre-hardening 45-stem v2 historical baseline and the post-hardening promoted v2 lexicon in `data/native_speaker_stem_audit_v2.json` and `docs/reports/2026-11-14-track1-v2-stem-audit.md`, reporting exact loanword precision before vs. after stop-list and induction hardening.

---

## 6. Component 4 — Clean Track 1 Re-Run & Verification

**Execution & Outputs:**
1. Reset `data/sentinel_buffer_v2.json` and `data/discovered_lexicon_v2.json` cleanly (removing stale pre-hardening buffer/lexicon state) and run:
   ```bash
   python scripts/run_continuous_learning.py
   ```
   across the 7 verified social media batches (`data/social_staged_v2/batch_001.json` through `batch_007.json`).
2. Verify all acceptance criteria:
   - **Loanword Precision:** `100%` of promoted roots in `data/discovered_lexicon_v2.json` are genuine loanwords/modern slang (`0` standard native Kazakh words or clipped fragments).
   - **Shadow Benchmark Guard:** `data/continuous_learning_eval_v2.json` records `zero_regression_verified == True` on the 500-document Phase 4 cross-domain benchmark (no regression in aggregate ROC-AUC or FPR@95%TPR).
   - **HF Space Byte Parity:** SHA256 hashes match 100% for `(src/auto_fst/guard.py, hf_space/auto_fst/guard.py)`, `(src/auto_fst/inducer.py, hf_space/auto_fst/inducer.py)`, and `(src/auto_fst/overlay.py, hf_space/auto_fst/overlay.py)`.
   - **Test Suite:** All Track 1 unit/integration suites (`tests/test_auto_fst_guard.py`, `tests/test_auto_fst_inducer.py`, `tests/test_auto_fst_overlay.py`, `tests/test_fst_sentinel.py`, `tests/test_continuous_learning_loop.py`, `tests/test_hf_space_bundle.py`, `tests/test_subproject4_phase4_stats.py`) pass with 0 failures after final edits.
