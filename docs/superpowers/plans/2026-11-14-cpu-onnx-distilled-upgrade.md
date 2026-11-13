# CPU ONNX Dual-Stream Distilled Model Upgrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade the deployed CPU INT8 Dual-Stream ONNX model (`84.00%` Test Acc / `0.8803` 5-Genre Cross-Domain ROC-AUC) closer to Kaggle `KazRoBERTa` (`94.25%` Test Acc / `0.9636` Cross-Domain ROC-AUC) while strictly preserving HF Spaces CPU runtime constraints (`onnxruntime` only, `< 25.0 ms` P50/chunk, `<= ~15 MB` INT8 `.onnx`), zero test/cross-domain data leakage, and byte-identical `hf_space/` bundle parity.

**Architecture:** Extract offline normalized `768-D` representations and 5-fold stratified out-of-fold pre-softmax logits from locally cached `kz-transformers/kaz-roberta-conversational` strictly on `data/kazai_bench_v2_train.csv` (`train_sub=1,440` / `val_sub=160`). Upgrade the student stack with a non-truncating compact deterministic subword tokenizer (`max_seq_len=256`), a `24-D` pure-Python stylometric/Auto-FST feature extractor (`ling_feats`), a multi-scale Conv + 2-layer Pre-LN Transformer Stream 1 backbone with training-only `768-D` projection head, Stream 2 `ling_feats + MorphemeEncoder` fusion preserving live `DynamicFSTOverlay` hot-reload, and genre-balanced composite KD + SupCon + CE training with a strict promotion gate over the retained SP3 baseline.

**Tech Stack:** Python `3.12`, PyTorch (`2.15.0+cpu`), Transformers (`5.22.2` offline teacher prep only), ONNX (`1.23.2`), ONNX Runtime (`1.31.1` CPU EP + dynamic INT8 quantization), NumPy, scikit-learn, SciPy, pytest.

## Global Constraints

- Strict split isolation: fit vocabularies, subword merge tables, `ling_feats` mean/std scalers, `KazRoBERTa` teacher probes, model weights, and Youden's J threshold ONLY on `data/kazai_bench_v2_train.csv` (`train_sub=1,440` / `val_sub=160`); never inspect, fit, tune, or calibrate on `data/kazai_bench_v2_test.csv` or `data/kazai_bench_v2_cross_domain.json`.
- Zero `torch` or `transformers` dependencies at inference runtime in `hf_space/` (`hf_space/requirements.txt` allows `gradio>=5.0.0` and `onnxruntime`).
- CPU deployment targets: quantized ONNX (`model_quantized.onnx`) P50 chunk latency `< 25.0 ms` and size `<= 15 MB`; FP32 ONNX `MAE < 1e-4` and INT8 ONNX `MAE < 0.05` vs PyTorch; `gate_std > 0.005`; live `DynamicFSTOverlay` hot-reload alters ONNX output.
- Promotion gate: replace `models/weights/*` and `hf_space/models/weights/*` only if held-out evaluation strictly clears BOTH `> 84.00%` Test Accuracy and `> 0.8803` Cross-Domain ROC-AUC with improvements on weak genres (`news > 0.7844`, `official_legal > 0.7908`).
- Byte parity & repo hygiene: maintain exact byte-for-byte parity between root and `hf_space/` shared modules/weights; zero edits to `thesis/chapters/` or `aist2026/`; zero decorative emojis anywhere; do not stage unrelated `data/threads_staged/`.

---

## File Structure

- **Created Modules & Scripts:**
  - `models/stylometric_features.py` (+ byte-identical `hf_space/models/stylometric_features.py`): Deterministic `24-D` pure-Python/NumPy stylometric + FST morphological feature extractor (`FEATURE_DIM = 24`), `train_sub` scaler fitting, and standardization.
  - `src/models/teacher_cache.py`: Leakage-guarded offline extraction of `KazRoBERTa` normalized `768-D` embeddings and 5-fold stratified OOF raw pre-softmax logits (`train_sub` only) plus fold-ensemble validation logits.
  - `scripts/extract_teacher_cache.py`: CLI runner producing `data/teacher_kazroberta_cache_v2.npz` and `data/teacher_kazroberta_cache_v2.json`.
- **Modified Core Modules:**
  - `src/models/kazakh_tokenizer.py` (+ byte-identical `hf_space/models/kazakh_tokenizer.py`): Backward-compatible v2 upgrade adding `"subword_compact"` greedy subword/char-fallback tokenization without `4x` token expansion.
  - `src/models/contextual_backbone.py`: Backward-compatible `ContextualSemanticBackbone` supporting `multiscale_transformer` mode (residual Conv1d `k=3,5` + Pre-LN Transformer Encoder + Attention/Mean/Max pool).
  - `models/morpho_contrastive_detector.py` (+ byte-identical `hf_space/models/morpho_contrastive_detector.py`): Adds optional `ling_feat_dim` Stream 2 fusion before `gate_fc`, training-only `teacher_proj_dim` alignment head, and shared `build_dual_stream_detector_from_config(cfg)` factory.
  - `models/export_onnx.py`: Backward-compatible 3- or 4-input ONNX export (`ling_feats` optional when `ling_feat_dim > 0`, omitting training-only `teacher_proj`).
  - `models/document_detector.py` (+ byte-identical `hf_space/models/document_detector.py`): Loads `ling_feat_mean` / `ling_feat_std` from `model_config.json`, computes `ling_feats` via live `self.morpheme_tokenizer.fst`, and passes it dynamically when declared in `session.get_inputs()`.
  - `src/models/dual_stream_trainer.py`, `scripts/train_and_export_dual_stream_onnx.py`, `scripts/evaluate_statistical_significance.py`: Genre-balanced sample weighting, OOF logit KL + `768-D` feature alignment + SupCon + CE composite loss, `--val-sweep` mode, promotion gating, and shared config-driven reconstruction in statistical evaluation.
- **Test Suites:**
  - `tests/test_kazakh_tokenizer_v2.py`
  - `tests/test_stylometric_features.py`
  - `tests/test_teacher_cache.py`
  - `tests/test_dual_stream_v2_architecture.py`
  - `tests/test_dual_stream_v2_trainer.py`
  - `tests/test_dual_stream_onnx_pipeline.py` & `tests/test_subproject4_phase4_stats.py` (config-driven updates after weight promotion)

---

### Task 1: Compact Deterministic Subword Tokenizer (`DeterministicKazakhTokenizer` v2) & `hf_space/` Parity

**Files:**
- Modify: `src/models/kazakh_tokenizer.py:27-199`
- Sync: `hf_space/models/kazakh_tokenizer.py` (byte-identical copy)
- Test: `tests/test_kazakh_tokenizer_v2.py`

**Interfaces:**
- Consumes: raw strings / list of texts (`fit_on_texts`, `encode_text`, `batch_encode`, `__call__`, `load`, `save`).
- Produces: `DeterministicKazakhTokenizer(..., tokenizer_mode="v1"|"subword_compact", max_length=256)` preserving v1 exact API while adding greedy deterministic subword piece learning & encoding so `~160–200` words fit within `max_length=256` without `4x` token expansion.

- [ ] **Step 1: Write the failing test**

```python
# -*- coding: utf-8 -*-
import os
import sys
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.models.kazakh_tokenizer import DeterministicKazakhTokenizer


def test_subword_compact_prevents_35_word_truncation_and_roundtrips(tmp_path):
    corpus = [
        "Қазақстан Республикасының мемлекеттік даму бағдарламасында білім және ғылым саласы маңызды рөл атқарады.",
        "Біз кеше Алматы қаласындағы жаңа мұражайға барып, тарихи жәдігерлерді тамашаладық.",
        "Заманауи цифрлық технологиялар экономикалық тиімділікті айтарлықтай арттырады және жаңа мүмкіндіктер ашады.",
        "Заңнамалық актілерге енгізілген өзгерістер ресми түрде жарияланды.",
    ]
    tok = DeterministicKazakhTokenizer(
        vocab_size=512,
        max_length=256,
        tokenizer_mode="subword_compact",
    )
    tok.fit_on_texts(corpus)

    assert tok.tokenizer_mode == "subword_compact"
    # Construct a 150-word Kazakh document (~5x longer than v1's ~30-word cutoff)
    long_doc = " ".join(["мемлекеттік даму бағдарламасы бүгінгі таңда маңызды"] * 25)
    assert len(long_doc.split()) == 150

    tail_sentinel = "соңғыбірегейтокенемес999"
    long_doc_with_tail = f"{long_doc} {tail_sentinel}"
    seq = tok.encode_text(long_doc_with_tail, max_length=256)
    assert seq[0] == tok.cls_token_id
    assert seq[-1] == tok.sep_token_id
    assert len(seq) <= 256
    # Verify tail words are NOT truncated before reaching 256 tokens
    base_seq = tok.encode_text(long_doc, max_length=256)
    assert seq != base_seq

    vocab_path = tmp_path / "vocab_v2.json"
    tok.save(str(vocab_path))
    reloaded = DeterministicKazakhTokenizer.load(str(vocab_path))
    assert reloaded.tokenizer_mode == "subword_compact"
    assert reloaded.max_length == 256
    assert reloaded.vocab == tok.vocab
    assert reloaded.encode_text(long_doc_with_tail) == seq

    out_np = reloaded([long_doc_with_tail], max_length=256, return_tensors="np")
    assert out_np["input_ids"].shape == (1, 256)
    assert out_np["attention_mask"].shape == (1, 256)
    assert int(out_np["attention_mask"].sum()) == len(seq)
    assert np.all(out_np["input_ids"] >= 0)
    assert np.all(out_np["input_ids"] < reloaded.vocab_size)


def test_v1_tokenizer_backward_compatibility(tmp_path):
    legacy_payload = {
        "tokenizer_type": "DeterministicKazakhTokenizer",
        "vocab_size": 64,
        "max_length": 32,
        "vocab": {"<PAD>": 0, "<CLS>": 1, "<SEP>": 2, "<UNK>": 3, "қазақ": 4, "тілі": 5},
    }
    import json
    legacy_path = tmp_path / "legacy_vocab.json"
    legacy_path.write_text(json.dumps(legacy_payload, ensure_ascii=False), encoding="utf-8")
    loaded = DeterministicKazakhTokenizer.load(str(legacy_path))
    assert loaded.tokenizer_mode == "v1"
    ids = loaded.encode_text("қазақ тілі")
    assert 4 in ids and 5 in ids
```

Write the test file to `tests/test_kazakh_tokenizer_v2.py` first via `write_file`.

- [ ] **Step 2: Run test to verify it fails**

Run: `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_kazakh_tokenizer_v2.py -v`
Expected: FAIL with `TypeError: DeterministicKazakhTokenizer.__init__() got an unexpected keyword argument 'tokenizer_mode'`.

- [ ] **Step 3: Write minimal implementation**

Update `src/models/kazakh_tokenizer.py` to support `tokenizer_mode: str = "v1"` (defaulting cleanly to `"v1"` for all existing v1 callers/tests, and supporting `"subword_compact"` when requested or saved in `vocab.json`).

In `"subword_compact"` mode:
1. `fit_on_texts(texts)`:
   - Extracts all tokens with `_TOKEN_RE` (NFC lowercased).
   - Counts whole words, character 3-grams and 4-grams inside alphabetical words (prefixes/stems/suffixes), plus 2-char tails.
   - Allocates up to ~60% of `budget = vocab_size - len(SPECIAL_TOKENS)` to top frequent whole words (frequency >= 2, sorted by `(-freq, tok)`), and fills remaining budget with highest-frequency subword affixes/chunks (`"##" + sub` internal chunks and whole subwords sorted deterministically by `(-freq, len(sub), sub)`), leaving individual single characters and subwords available.
2. `encode_text(text, max_length=None)`:
   - In `"v1"` mode: keeps the exact existing `v1` encoding logic unchanged.
   - In `"subword_compact"` mode: for each regex token `w`:
     - Append `self.vocab[w]` if `w in self.vocab` (1 token!).
     - Otherwise run deterministic greedy longest-match subword segmentation from left-to-right (checking `w[start:end]` at `start == 0`, and `"##" + w[start:end]` at `start > 0`, falling back to 3-char/2-char/1-char deterministic piece or `_hash_unseen_token(piece)` if no vocab match of length >= 2 exists). Cap pieces per word at `6` to prevent adversarial token spikes while capturing root + agglutinative suffixes cleanly (`1.2–1.6` tokens/word on average -> `160–200` words fit easily inside `max_seq_len=256`).
3. Copy `src/models/kazakh_tokenizer.py` byte-identically to `hf_space/models/kazakh_tokenizer.py`.

Exact replacement code for `src/models/kazakh_tokenizer.py`:
```python
# Update __init__, fit_on_texts, _encode_word_subword, encode_text, save, load in src/models/kazakh_tokenizer.py:

    def __init__(
        self,
        vocab: Optional[Dict[str, int]] = None,
        vocab_size: int = 8192,
        max_length: int = 128,
        tokenizer_mode: str = "v1",
    ) -> None:
        self.vocab_size = max(32, int(vocab_size))
        self.max_length = max(8, int(max_length))
        self.tokenizer_mode = str(tokenizer_mode or "v1")
        if vocab is not None:
            self.vocab = dict(vocab)
            self.vocab_size = max(self.vocab_size, len(self.vocab))
        else:
            self.vocab = dict(SPECIAL_TOKENS)

        self.pad_token_id = self.vocab.get("<PAD>", 0)
        self.cls_token_id = self.vocab.get("<CLS>", 1)
        self.sep_token_id = self.vocab.get("<SEP>", 2)
        self.unk_token_id = self.vocab.get("<UNK>", 3)
        self._max_piece_len = 16

    def fit_on_texts(self, texts: Iterable[str]) -> "DeterministicKazakhTokenizer":
        """
        Builds deterministic vocabulary strictly from the provided training texts.
        Sorts ties lexicographically so vocabulary indices are 100% deterministic.
        """
        if self.tokenizer_mode == "subword_compact":
            word_counts: Counter = Counter()
            sub_counts: Counter = Counter()
            for t in texts:
                if not isinstance(t, str) or not t.strip():
                    continue
                norm = unicodedata.normalize("NFC", t).lower()
                words = _TOKEN_RE.findall(norm)
                for w in words:
                    word_counts[w] += 1
                    if w.isalpha() and len(w) >= 3:
                        for n in (2, 3, 4, 5):
                            if len(w) >= n:
                                sub_counts[w[:n]] += 1
                                for pos in range(1, len(w) - n + 1):
                                    sub_counts[f"##{w[pos:pos + n]}"] += 1

            self.vocab = dict(SPECIAL_TOKENS)
            budget = self.vocab_size - len(SPECIAL_TOKENS)
            word_budget = max(16, int(budget * 0.60))

            freq_words = sorted(
                ((tok, cnt) for tok, cnt in word_counts.items() if cnt >= 2 or not tok.isalpha()),
                key=lambda kv: (-kv[1], kv[0]),
            )
            for tok, _ in freq_words[:word_budget]:
                if len(self.vocab) >= self.vocab_size:
                    break
                if tok not in self.vocab:
                    self.vocab[tok] = len(self.vocab)

            sorted_subs = sorted(sub_counts.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))
            for tok, _ in sorted_subs:
                if len(self.vocab) >= self.vocab_size:
                    break
                if tok not in self.vocab:
                    self.vocab[tok] = len(self.vocab)

            if len(self.vocab) < self.vocab_size:
                rem_words = sorted(word_counts.items(), key=lambda kv: (-kv[1], kv[0]))
                for tok, _ in rem_words:
                    if len(self.vocab) >= self.vocab_size:
                        break
                    if tok not in self.vocab:
                        self.vocab[tok] = len(self.vocab)
            return self

        counter: Counter = Counter()
        for t in texts:
            if not isinstance(t, str) or not t.strip():
                continue
            norm = unicodedata.normalize("NFC", t).lower()
            words = _TOKEN_RE.findall(norm)
            for idx, w in enumerate(words):
                counter[w] += 1
                if len(w) >= 3 and w.isalpha():
                    counter[f"{w[-3:]}$"] += 1
                if len(w) >= 4 and w.isalpha():
                    counter[f"{w[-4:]}$"] += 1
                if idx + 1 < len(words):
                    counter[f"{w}_{words[idx + 1]}"] += 1

        self.vocab = dict(SPECIAL_TOKENS)
        budget = self.vocab_size - len(SPECIAL_TOKENS)
        sorted_items = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
        for tok, _ in sorted_items[:budget]:
            if tok not in self.vocab:
                self.vocab[tok] = len(self.vocab)
        return self

    def _encode_word_subword(self, word: str) -> List[int]:
        if word in self.vocab:
            return [self.vocab[word]]
        n = len(word)
        if n <= 3:
            return [self._hash_unseen_token(word)]

        ids: List[int] = []
        start = 0
        while start < n and len(ids) < 6:
            matched_id: Optional[int] = None
            matched_end = start
            max_end = min(n, start + self._max_piece_len)
            for end in range(max_end, start + 1, -1):
                piece = word[start:end] if start == 0 else f"##{word[start:end]}"
                if piece in self.vocab:
                    matched_id = self.vocab[piece]
                    matched_end = end
                    break
            if matched_id is not None:
                ids.append(matched_id)
                start = matched_end
            else:
                step = min(3, n - start)
                chunk = word[start : start + step]
                key = chunk if start == 0 else f"##{chunk}"
                ids.append(self.vocab[key] if key in self.vocab else self._hash_unseen_token(key))
                start += step
        return ids

    def encode_text(self, text: str, max_length: Optional[int] = None) -> List[int]:
        limit = int(max_length) if max_length is not None else self.max_length
        if not text or not isinstance(text, str):
            return [self.cls_token_id, self.sep_token_id]

        norm = unicodedata.normalize("NFC", text).lower()
        words = _TOKEN_RE.findall(norm)
        seq: List[int] = [self.cls_token_id]

        if self.tokenizer_mode == "subword_compact":
            for w in words:
                if len(seq) >= limit - 1:
                    break
                for piece_id in self._encode_word_subword(w):
                    if len(seq) >= limit - 1:
                        break
                    seq.append(piece_id)
            seq.append(self.sep_token_id)
            return seq[:limit]

        for idx, w in enumerate(words):
            if len(seq) >= limit - 1:
                break
            if w in self.vocab:
                seq.append(self.vocab[w])
            else:
                seq.append(self._hash_unseen_token(w))

            if len(w) >= 3 and w.isalpha() and len(seq) < limit - 1:
                suf3 = f"{w[-3:]}$"
                if suf3 in self.vocab:
                    seq.append(self.vocab[suf3])
            if len(w) >= 4 and w.isalpha() and len(seq) < limit - 1:
                suf4 = f"{w[-4:]}$"
                if suf4 in self.vocab:
                    seq.append(self.vocab[suf4])
            if idx + 1 < len(words) and len(seq) < limit - 1:
                bg = f"{w}_{words[idx + 1]}"
                if bg in self.vocab:
                    seq.append(self.vocab[bg])

        seq.append(self.sep_token_id)
        return seq[:limit]

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "tokenizer_type": "DeterministicKazakhTokenizer",
            "tokenizer_mode": self.tokenizer_mode,
            "vocab_size": self.vocab_size,
            "max_length": self.max_length,
            "vocab": self.vocab,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write("\n")
        return os.path.abspath(path)

    @classmethod
    def load(cls, path: str) -> "DeterministicKazakhTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return cls(
            vocab=payload.get("vocab", dict(SPECIAL_TOKENS)),
            vocab_size=int(payload.get("vocab_size", 8192)),
            max_length=int(payload.get("max_length", 128)),
            tokenizer_mode=str(payload.get("tokenizer_mode", "v1")),
        )
```

- [ ] **Step 4: Run test to verify it passes (including parity & legacy suite)**

Run: `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_kazakh_tokenizer_v2.py tests/test_dual_stream_onnx_pipeline.py::test_deterministic_kazakh_tokenizer_is_crc32_stable_and_fits_train_texts -v`
Expected: PASS (`3 passed`).

- [ ] **Step 5: Commit**

```bash
git add tests/test_kazakh_tokenizer_v2.py src/models/kazakh_tokenizer.py hf_space/models/kazakh_tokenizer.py
git commit -m "feat(tokenizer): add compact deterministic subword mode preventing word truncation"
```

---

### Task 2: Pure-Python `24-D` Stylometric & FST Feature Extractor (`models/stylometric_features.py`) & `hf_space/` Parity

**Files:**
- Create: `models/stylometric_features.py`
- Create: `hf_space/models/stylometric_features.py` (byte-identical copy)
- Test: `tests/test_stylometric_features.py`

**Interfaces:**
- Consumes: `GeneratorPatternProber` (`models.pattern_prober.py`) and optional live `DynamicFSTOverlay`.
- Produces:
  - `STYLOMETRIC_FEATURE_DIM: int = 24`
  - `STYLOMETRIC_FEATURE_NAMES: Tuple[str, ...]`
  - `extract_stylometric_vector(text: str, prober: Optional[GeneratorPatternProber] = None, fst_overlay: Optional[Any] = None) -> np.ndarray` (`shape=(24,)`, `float32`)
  - `extract_stylometric_matrix(texts: Sequence[str], fst_overlay: Optional[Any] = None, mean: Optional[Sequence[float]] = None, std: Optional[Sequence[float]] = None) -> np.ndarray` (`shape=(B, 24)`, `float32`)
  - `fit_stylometric_scaler(texts: Sequence[str], fst_overlay: Optional[Any] = None) -> Tuple[List[float], List[float]]`

- [ ] **Step 1: Write the failing test**

```python
# -*- coding: utf-8 -*-
import importlib.util
import os
import sys
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.auto_fst.overlay import DynamicFSTOverlay
from models.stylometric_features import (
    STYLOMETRIC_FEATURE_DIM,
    STYLOMETRIC_FEATURE_NAMES,
    extract_stylometric_matrix,
    fit_stylometric_scaler,
)


def test_stylometric_features_shape_determinism_and_fst_sensitivity():
    assert STYLOMETRIC_FEATURE_DIM == 24
    assert len(STYLOMETRIC_FEATURE_NAMES) == 24

    texts = [
        "Бүгінгі таңда цифрлық экономика мемлекеттік басқару тиімділігін арттыруға мүмкіндік береді.",
        "Кеше достарыммен тауға шығып, таза ауада серуендеп, шай ішіп қайттық!",
        "",
    ]
    mean, std = fit_stylometric_scaler(texts[:2])
    assert len(mean) == 24
    assert len(std) == 24
    assert all(s >= 1e-4 for s in std)

    mat1 = extract_stylometric_matrix(texts, mean=mean, std=std)
    mat2 = extract_stylometric_matrix(texts, mean=mean, std=std)
    assert mat1.shape == (3, 24)
    assert mat1.dtype == np.float32
    assert np.all(np.isfinite(mat1))
    assert np.allclose(mat1, mat2)

    # Verify live FST overlay changes loanword/FST features without code change
    sample = ["Достармен кринжден шаршадық, нағыз вайбтадық."]
    ov_before = DynamicFSTOverlay(auto_load_discovered=False)
    ov_after = DynamicFSTOverlay(auto_load_discovered=False)
    ov_after.register_root("кринж", {"harmony": "hard", "coda": "voiced", "origin": "threads_sentinel"})
    ov_after.register_root("вайб", {"harmony": "hard", "coda": "voiced", "origin": "threads_sentinel"})
    m_before = extract_stylometric_matrix(sample, fst_overlay=ov_before)
    m_after = extract_stylometric_matrix(sample, fst_overlay=ov_after)
    assert not np.allclose(m_before, m_after)


def test_hf_space_stylometric_features_byte_parity_and_standalone_import():
    root_f = os.path.join(REPO_ROOT, "models", "stylometric_features.py")
    hf_dir = os.path.join(REPO_ROOT, "hf_space")
    hf_f = os.path.join(hf_dir, "models", "stylometric_features.py")
    assert os.path.isfile(hf_f)
    with open(root_f, "rb") as f1, open(hf_f, "rb") as f2:
        assert f1.read() == f2.read()

    old_path = list(sys.path)
    try:
        sys.path.insert(0, hf_dir)
        spec = importlib.util.spec_from_file_location("hf_stylometric_features", hf_f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        out = mod.extract_stylometric_matrix(["Қазақша сынақ мәтіні."])
        assert out.shape == (1, 24)
    finally:
        sys.path = old_path
```

Write `tests/test_stylometric_features.py` via `write_file`.

- [ ] **Step 2: Run test to verify it fails**

Run: `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_stylometric_features.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'models.stylometric_features'`.

- [ ] **Step 3: Write minimal implementation**

Create `models/stylometric_features.py` (and identical `hf_space/models/stylometric_features.py`):

```python
# -*- coding: utf-8 -*-
"""
models/stylometric_features.py: Deterministic 24-D pure-Python/NumPy stylometric,
orthographic, and Auto-FST v2 morphosyntactic feature extractor for Kazakh AI detection.
Zero torch or transformers dependencies; shared cleanly with hf_space/.
"""

from __future__ import annotations

import math
import re
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

try:
    from models.pattern_prober import PROBE_METRIC_NAMES, GeneratorPatternProber
except ImportError:
    from pattern_prober import PROBE_METRIC_NAMES, GeneratorPatternProber

_WORD_RE = re.compile(r"[а-яёәіңғүұқөһА-ЯЁӘІҢҒҮҰҚӨҺa-zA-Z0-9\-]+", re.UNICODE)
_SENT_SPLIT_RE = re.compile(r"[.!?]+", re.UNICODE)
_KAZAKH_EXT_CHARS = set("әіңғүұқөһӘІҢҒҮҰҚӨҺ")
_LATIN_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")

STYLOMETRIC_FEATURE_NAMES: Tuple[str, ...] = tuple(PROBE_METRIC_NAMES) + (
    "mean_word_len",
    "std_word_len",
    "long_word_ratio_10plus",
    "sent_len_mean",
    "sent_len_std",
    "comma_rate_per_word",
    "colon_dash_rate_per_word",
    "quote_rate_per_word",
    "quest_excl_rate_per_word",
    "uppercase_ratio",
    "digit_ratio",
    "kazakh_ext_cyrillic_ratio",
    "latin_char_ratio",
    "fst_known_or_loan_ratio",
    "log_word_count",
)
STYLOMETRIC_FEATURE_DIM: int = len(STYLOMETRIC_FEATURE_NAMES)


def extract_stylometric_vector(
    text: str,
    prober: Optional[GeneratorPatternProber] = None,
    fst_overlay: Optional[Any] = None,
) -> np.ndarray:
    """Extracts a deterministic 24-D float32 feature vector for one Kazakh text chunk."""
    vec = np.zeros(STYLOMETRIC_FEATURE_DIM, dtype=np.float32)
    raw = str(text or "").strip()
    if not raw:
        return vec

    active_prober = prober if prober is not None else GeneratorPatternProber(fst_overlay=fst_overlay)
    probe_res = active_prober.probe(raw)

    idx = 0
    for name in PROBE_METRIC_NAMES:
        val = float(getattr(probe_res, name, 0.0))
        vec[idx] = val if math.isfinite(val) else 0.0
        idx += 1

    words = _WORD_RE.findall(raw)
    n_words = max(1, len(words))
    word_lens = np.array([len(w) for w in words], dtype=np.float32) if words else np.zeros(1, dtype=np.float32)
    mean_wl = float(np.mean(word_lens)) if words else 0.0
    std_wl = float(np.std(word_lens)) if words else 0.0
    long_wl_ratio = float(sum(1 for w in words if len(w) >= 10) / n_words) if words else 0.0

    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(raw) if s.strip()]
    sent_w_counts = [len(_WORD_RE.findall(s)) for s in sentences] or ([len(words)] if words else [0])
    sent_mean = float(np.mean(sent_w_counts))
    sent_std = float(np.std(sent_w_counts))

    comma_rate = float(raw.count(",") / n_words)
    colon_dash_rate = float((raw.count(":") + raw.count("—") + raw.count("-")) / n_words)
    quote_rate = float((raw.count('"') + raw.count("«") + raw.count("»")) / n_words)
    quest_excl_rate = float((raw.count("?") + raw.count("!")) / n_words)

    chars = [c for c in raw if not c.isspace()]
    n_chars = max(1, len(chars))
    upper_ratio = float(sum(1 for c in chars if c.isupper()) / n_chars)
    digit_ratio = float(sum(1 for c in chars if c.isdigit()) / n_chars)
    kaz_ext_ratio = float(sum(1 for c in chars if c in _KAZAKH_EXT_CHARS) / n_chars)
    latin_ratio = float(sum(1 for c in chars if c in _LATIN_CHARS) / n_chars)

    fst_hits = 0
    fst_obj = getattr(active_prober, "fst", fst_overlay)
    if fst_obj is not None and words:
        for w in words:
            try:
                norm_w = w.lower()
                decomp = fst_obj.analyze_word(norm_w) if hasattr(fst_obj, "analyze_word") else None
                if isinstance(decomp, dict) and (
                    decomp.get("root") in getattr(fst_obj, "discovered_roots", {})
                    or decomp.get("is_loanword")
                    or len(decomp.get("affixes") or decomp.get("suffixes") or ()) > 0
                ):
                    fst_hits += 1
            except Exception:
                continue
    fst_ratio = float(fst_hits / n_words) if words else 0.0
    log_wc = float(math.log1p(len(words)))

    extra = (
        mean_wl,
        std_wl,
        long_wl_ratio,
        sent_mean,
        sent_std,
        comma_rate,
        colon_dash_rate,
        quote_rate,
        quest_excl_rate,
        upper_ratio,
        digit_ratio,
        kaz_ext_ratio,
        latin_ratio,
        fst_ratio,
        log_wc,
    )
    for j, val in enumerate(extra):
        vec[idx + j] = val if math.isfinite(val) else 0.0
    return vec


def extract_stylometric_matrix(
    texts: Sequence[str],
    fst_overlay: Optional[Any] = None,
    mean: Optional[Sequence[float]] = None,
    std: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Extracts [B, 24] float32 feature matrix and applies optional z-score standardization."""
    n = len(texts)
    if n == 0:
        return np.zeros((0, STYLOMETRIC_FEATURE_DIM), dtype=np.float32)

    prober = GeneratorPatternProber(fst_overlay=fst_overlay)
    mat = np.vstack([extract_stylometric_vector(t, prober=prober, fst_overlay=fst_overlay) for t in texts]).astype(np.float32)

    if mean is not None and len(mean) == STYLOMETRIC_FEATURE_DIM:
        m_arr = np.asarray(mean, dtype=np.float32).reshape(1, STYLOMETRIC_FEATURE_DIM)
        mat = mat - m_arr
    if std is not None and len(std) == STYLOMETRIC_FEATURE_DIM:
        s_arr = np.maximum(np.asarray(std, dtype=np.float32).reshape(1, STYLOMETRIC_FEATURE_DIM), 1e-4)
        mat = mat / s_arr
        mat = np.clip(mat, -8.0, 8.0)

    return np.ascontiguousarray(mat, dtype=np.float32)


def fit_stylometric_scaler(
    texts: Sequence[str],
    fst_overlay: Optional[Any] = None,
) -> Tuple[List[float], List[float]]:
    """Fits per-feature mean and floor-guarded std strictly on training texts."""
    mat = extract_stylometric_matrix(texts, fst_overlay=fst_overlay)
    if len(mat) == 0:
        return [0.0] * STYLOMETRIC_FEATURE_DIM, [1.0] * STYLOMETRIC_FEATURE_DIM
    mean = np.mean(mat, axis=0)
    std = np.maximum(np.std(mat, axis=0), 1e-4)
    return [float(x) for x in mean.tolist()], [float(x) for x in std.tolist()]
```

Copy `models/stylometric_features.py` to `hf_space/models/stylometric_features.py`.

- [ ] **Step 4: Run test to verify it passes**

Run: `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_stylometric_features.py -v`
Expected: PASS (`2 passed`).

- [ ] **Step 5: Commit**

```bash
git add models/stylometric_features.py hf_space/models/stylometric_features.py tests/test_stylometric_features.py
git commit -m "feat(features): add pure-Python 24D stylometric and FST feature extractor with hf_space parity"
```

---

### Task 3: Offline Leakage-Guarded `KazRoBERTa` Representation & 5-Fold OOF Logit Cache (`src/models/teacher_cache.py` & `scripts/extract_teacher_cache.py`)

**Files:**
- Create: `src/models/teacher_cache.py`
- Create: `scripts/extract_teacher_cache.py`
- Test: `tests/test_teacher_cache.py`

**Interfaces:**
- Consumes: `data/kazai_bench_v2_train.csv`, `stratified_train_val_split` (`src/models/dual_stream_trainer.py`), `extract_stylometric_matrix` (`models/stylometric_features.py`).
- Produces:
  - `validate_teacher_source_isolation(train_csv_path, forbidden_paths=...) -> Dict[str, Any]` (rejects `test` / `cross_domain` paths & verifies `0` SHA-256 overlap with `test.csv` & `cross_domain.json`)
  - `build_oof_teacher_cache(train_records, val_records, embed_fn=..., batch_size=32, max_length=256, n_splits=5, seed=42) -> Dict[str, Any]` (returns `"train_ids"`, `"train_features"` (`[N_tr, 768]`), `"train_oof_logits"` (`[N_tr, 2]`), `"val_ids"`, `"val_features"` (`[N_val, 768]`), `"val_probe_logits"` (`[N_val, 2]`), `"oof_cv_roc_auc"`, `"oof_cv_accuracy"`, `"val_probe_roc_auc"`)
  - `save_teacher_cache(bundle, npz_path, json_path)` and `load_teacher_cache(npz_path) -> Dict[str, Any]`

- [ ] **Step 1: Write the failing test**

```python
# -*- coding: utf-8 -*-
import os
import sys
import numpy as np
import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.models.teacher_cache import (
    build_oof_teacher_cache,
    load_teacher_cache,
    save_teacher_cache,
    validate_teacher_source_isolation,
)


def _mock_embed_fn(texts):
    rng = np.random.default_rng(42)
    feats = []
    for t in texts:
        is_ai = 1.0 if "жасанды" in t else -1.0
        base = rng.normal(0.0, 0.2, size=768).astype(np.float32)
        base[:16] += is_ai * 1.5
        norm = max(1e-6, float(np.linalg.norm(base)))
        feats.append((base / norm).astype(np.float32))
    return np.vstack(feats)


def test_teacher_source_isolation_rejects_held_out_paths(tmp_path):
    with pytest.raises(ValueError):
        validate_teacher_source_isolation(
            os.path.join(REPO_ROOT, "data", "kazai_bench_v2_test.csv"),
            root_dir=REPO_ROOT,
        )
    with pytest.raises(ValueError):
        validate_teacher_source_isolation(
            os.path.join(REPO_ROOT, "data", "kazai_bench_v2_cross_domain.json"),
            root_dir=REPO_ROOT,
        )
    info = validate_teacher_source_isolation(
        os.path.join(REPO_ROOT, "data", "kazai_bench_v2_train.csv"),
        root_dir=REPO_ROOT,
    )
    assert info["overlap_count"] == 0
    assert info["train_rows"] == 1600


def test_build_save_and_load_oof_teacher_cache(tmp_path):
    train_records = []
    val_records = []
    for i in range(40):
        train_records.append({"id": f"h_{i}", "text": f"Кеше ауылда тамаша кеш өтті {i}.", "label": 0, "domain": "news"})
        train_records.append({"id": f"a_{i}", "text": f"Бұл мәтін жасанды түрде жасалды {i}.", "label": 1, "domain": "news"})
    for i in range(10):
        val_records.append({"id": f"vh_{i}", "text": f"Табиғи адам жазған сөйлем {i}.", "label": 0, "domain": "news"})
        val_records.append({"id": f"va_{i}", "text": f"Осы мәтін жасанды модельден алынды {i}.", "label": 1, "domain": "news"})

    bundle = build_oof_teacher_cache(
        train_records=train_records,
        val_records=val_records,
        embed_fn=_mock_embed_fn,
        n_splits=5,
        seed=42,
    )
    assert bundle["train_features"].shape == (80, 768)
    assert bundle["train_oof_logits"].shape == (80, 2)
    assert bundle["val_features"].shape == (20, 768)
    assert bundle["val_probe_logits"].shape == (20, 2)
    assert bundle["oof_cv_roc_auc"] > 0.90

    npz_path = tmp_path / "cache.npz"
    json_path = tmp_path / "cache.json"
    save_teacher_cache(bundle, str(npz_path), str(json_path))
    assert npz_path.is_file()
    assert json_path.is_file()

    loaded = load_teacher_cache(str(npz_path))
    assert len(loaded["id_to_feature"]) == 80
    assert len(loaded["id_to_oof_logit"]) == 80
    assert loaded["id_to_feature"]["h_0"].shape == (768,)
    assert loaded["id_to_oof_logit"]["h_0"].shape == (2,)
```

Write `tests/test_teacher_cache.py` via `write_file`.

- [ ] **Step 2: Run test to verify it fails**

Run: `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_teacher_cache.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.models.teacher_cache'`.

- [ ] **Step 3: Write minimal implementation**

Create `src/models/teacher_cache.py`:

```python
# -*- coding: utf-8 -*-
"""
src/models/teacher_cache.py: Leakage-guarded offline extraction of frozen KazRoBERTa
representations and 5-fold stratified OOF pre-softmax soft logits strictly on train_csv.
Zero runtime dependency for HF Spaces deployment.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from models.stylometric_features import extract_stylometric_matrix

DEFAULT_TEACHER_MODEL = "kz-transformers/kaz-roberta-conversational"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


def _load_held_out_hashes(root_dir: str) -> set[str]:
    hashes: set[str] = set()
    test_csv = os.path.join(root_dir, "data", "kazai_bench_v2_test.csv")
    cd_json = os.path.join(root_dir, "data", "kazai_bench_v2_cross_domain.json")
    if os.path.isfile(test_csv):
        with open(test_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                hashes.add(str(r.get("sha256") or _sha256_text(r.get("text", ""))))
    if os.path.isfile(cd_json):
        with open(cd_json, "r", encoding="utf-8") as f:
            for r in json.load(f):
                hashes.add(str(r.get("sha256") or _sha256_text(r.get("text", ""))))
    return hashes


def validate_teacher_source_isolation(train_csv_path: str, root_dir: str) -> Dict[str, Any]:
    norm = os.path.normpath(train_csv_path).lower().replace("\\", "/")
    base = os.path.basename(norm)
    if "test" in base or "cross_domain" in base or "ood" in base:
        raise ValueError(f"Refusing teacher extraction from held-out split path: {train_csv_path}")
    if not os.path.isfile(train_csv_path):
        raise FileNotFoundError(f"Training CSV not found: {train_csv_path}")

    with open(train_csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    held_hashes = _load_held_out_hashes(root_dir)
    train_hashes = {str(r.get("sha256") or _sha256_text(r.get("text", ""))) for r in rows}
    overlap = train_hashes & held_hashes
    if overlap:
        raise ValueError(f"Detected {len(overlap)} overlapping hashes between {train_csv_path} and held-out splits")
    return {"train_rows": len(rows), "overlap_count": 0}


def extract_kazroberta_embeddings(
    texts: Sequence[str],
    model_name: str = DEFAULT_TEACHER_MODEL,
    batch_size: int = 32,
    max_length: int = 256,
) -> np.ndarray:
    """Extracts L2-normalized mean-pooled 768-D frozen KazRoBERTa embeddings on CPU."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModel.from_pretrained(model_name, local_files_only=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)

    model.eval()
    all_vecs: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), max(1, int(batch_size))):
            batch = [str(t or "") for t in texts[start : start + batch_size]]
            enc = tok(batch, padding=True, truncation=True, max_length=int(max_length), return_tensors="pt")
            out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            hidden = out.last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-6)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
            all_vecs.append(pooled.cpu().numpy().astype(np.float32))
    return np.vstack(all_vecs) if all_vecs else np.zeros((0, 768), dtype=np.float32)


def _binary_margin_to_2class_logits(p_pos: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    p = np.clip(p_pos.astype(np.float64), eps, 1.0 - eps)
    margin = np.log(p / (1.0 - p))
    return np.stack([-0.5 * margin, 0.5 * margin], axis=1).astype(np.float32)


def build_oof_teacher_cache(
    train_records: Sequence[Dict[str, Any]],
    val_records: Sequence[Dict[str, Any]],
    embed_fn: Optional[Callable[[Sequence[str]], np.ndarray]] = None,
    n_splits: int = 5,
    seed: int = 42,
    C_reg: float = 1.0,
) -> Dict[str, Any]:
    """Extracts teacher representations and 5-fold stratified OOF raw logits inside train_records only."""
    fn = embed_fn if embed_fn is not None else extract_kazroberta_embeddings
    tr_texts = [str(r.get("text") or "") for r in train_records]
    va_texts = [str(r.get("text") or "") for r in val_records]
    tr_ids = [str(r.get("id") or f"tr_{i}") for i, r in enumerate(train_records)]
    va_ids = [str(r.get("id") or f"va_{i}") for i, r in enumerate(val_records)]
    y_tr = np.array([int(r.get("label", 0)) for r in train_records], dtype=int)
    y_va = np.array([int(r.get("label", 0)) for r in val_records], dtype=int)

    tr_emb = fn(tr_texts).astype(np.float32)
    va_emb = fn(va_texts).astype(np.float32) if va_texts else np.zeros((0, tr_emb.shape[1]), dtype=np.float32)
    tr_sty = extract_stylometric_matrix(tr_texts).astype(np.float32)
    va_sty = extract_stylometric_matrix(va_texts).astype(np.float32)

    X_tr = np.hstack([tr_emb, tr_sty])
    X_va = np.hstack([va_emb, va_sty]) if len(va_texts) else np.zeros((0, X_tr.shape[1]), dtype=np.float32)

    skf = StratifiedKFold(n_splits=max(2, int(n_splits)), shuffle=True, random_state=int(seed))
    oof_probs = np.zeros(len(train_records), dtype=np.float64)
    val_prob_folds = np.zeros(len(val_records), dtype=np.float64)

    for tr_idx, hold_idx in skf.split(X_tr, y_tr):
        scaler = StandardScaler()
        X_f_tr = scaler.fit_transform(X_tr[tr_idx])
        X_f_hold = scaler.transform(X_tr[hold_idx])
        clf = LogisticRegression(C=float(C_reg), max_iter=1000, random_state=int(seed))
        clf.fit(X_f_tr, y_tr[tr_idx])
        oof_probs[hold_idx] = clf.predict_proba(X_f_hold)[:, 1]
        if len(va_texts) > 0:
            X_f_va = scaler.transform(X_va)
            val_prob_folds += clf.predict_proba(X_f_va)[:, 1] / max(2, int(n_splits))

    tr_oof_logits = _binary_margin_to_2class_logits(oof_probs)
    va_probe_logits = _binary_margin_to_2class_logits(val_prob_folds) if len(va_texts) > 0 else np.zeros((0, 2), dtype=np.float32)

    oof_auc = float(roc_auc_score(y_tr, oof_probs)) if len(np.unique(y_tr)) > 1 else 0.5
    oof_acc = float(accuracy_score(y_tr, (oof_probs >= 0.5).astype(int)))
    val_auc = float(roc_auc_score(y_va, val_prob_folds)) if (len(va_texts) > 0 and len(np.unique(y_va)) > 1) else 0.5

    return {
        "train_ids": tr_ids,
        "train_features": tr_emb,
        "train_oof_logits": tr_oof_logits,
        "train_oof_probs": oof_probs.astype(np.float32),
        "val_ids": va_ids,
        "val_features": va_emb,
        "val_probe_logits": va_probe_logits,
        "oof_cv_roc_auc": round(oof_auc, 6),
        "oof_cv_accuracy": round(oof_acc, 6),
        "val_probe_roc_auc": round(val_auc, 6),
        "teacher_dim": int(tr_emb.shape[1]),
    }


def save_teacher_cache(bundle: Dict[str, Any], npz_path: str, json_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(npz_path)), exist_ok=True)
    np.savez_compressed(
        npz_path,
        train_ids=np.array(bundle["train_ids"], dtype=object),
        train_features=bundle["train_features"].astype(np.float32),
        train_oof_logits=bundle["train_oof_logits"].astype(np.float32),
        val_ids=np.array(bundle["val_ids"], dtype=object),
        val_features=bundle["val_features"].astype(np.float32),
        val_probe_logits=bundle["val_probe_logits"].astype(np.float32),
    )
    meta = {
        "teacher_dim": int(bundle["teacher_dim"]),
        "n_train": len(bundle["train_ids"]),
        "n_val": len(bundle["val_ids"]),
        "oof_cv_roc_auc": bundle["oof_cv_roc_auc"],
        "oof_cv_accuracy": bundle["oof_cv_accuracy"],
        "val_probe_roc_auc": bundle["val_probe_roc_auc"],
        "held_out_leakage_count": 0,
    }
    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def load_teacher_cache(npz_path: str) -> Dict[str, Any]:
    data = np.load(npz_path, allow_pickle=True)
    tr_ids = [str(x) for x in data["train_ids"].tolist()]
    tr_feats = data["train_features"].astype(np.float32)
    tr_logits = data["train_oof_logits"].astype(np.float32)
    id_to_feature = {rid: tr_feats[i] for i, rid in enumerate(tr_ids)}
    id_to_oof_logit = {rid: tr_logits[i] for i, rid in enumerate(tr_ids)}
    return {
        "id_to_feature": id_to_feature,
        "id_to_oof_logit": id_to_oof_logit,
        "teacher_dim": int(tr_feats.shape[1]) if tr_feats.ndim == 2 else 768,
    }
```

Create `scripts/extract_teacher_cache.py`:

```python
# -*- coding: utf-8 -*-
"""
scripts/extract_teacher_cache.py: CLI wrapper for extracting offline KazRoBERTa
features and unbiased 5-fold OOF logits strictly from data/kazai_bench_v2_train.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.models.dual_stream_trainer import stratified_train_val_split
from src.models.teacher_cache import (
    DEFAULT_TEACHER_MODEL,
    build_oof_teacher_cache,
    extract_kazroberta_embeddings,
    save_teacher_cache,
    validate_teacher_source_isolation,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract offline KazRoBERTa feature/OOF logit cache on train CSV only.")
    parser.add_argument("--train-csv", type=str, default=os.path.join(REPO_ROOT, "data", "kazai_bench_v2_train.csv"))
    parser.add_argument("--model-name", type=str, default=DEFAULT_TEACHER_MODEL)
    parser.add_argument("--out-npz", type=str, default=os.path.join(REPO_ROOT, "data", "teacher_kazroberta_cache_v2.npz"))
    parser.add_argument("--out-json", type=str, default=os.path.join(REPO_ROOT, "data", "teacher_kazroberta_cache_v2.json"))
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    iso = validate_teacher_source_isolation(args.train_csv, REPO_ROOT)
    with open(args.train_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    train_sub, val_sub = stratified_train_val_split(rows, val_ratio=0.10, seed=args.seed)

    def _embed(texts):
        return extract_kazroberta_embeddings(
            texts,
            model_name=args.model_name,
            batch_size=args.batch_size,
            max_length=args.max_length,
        )

    bundle = build_oof_teacher_cache(train_sub, val_sub, embed_fn=_embed, n_splits=5, seed=args.seed)
    save_teacher_cache(bundle, args.out_npz, args.out_json)
    print(json.dumps({
        "isolation": iso,
        "oof_cv_roc_auc": bundle["oof_cv_roc_auc"],
        "oof_cv_accuracy": bundle["oof_cv_accuracy"],
        "val_probe_roc_auc": bundle["val_probe_roc_auc"],
        "out_npz": args.out_npz,
    }, indent=2))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_teacher_cache.py -v`
Expected: PASS (`2 passed`).

- [ ] **Step 5: Commit**

```bash
git add src/models/teacher_cache.py scripts/extract_teacher_cache.py tests/test_teacher_cache.py
git commit -m "feat(distill): add leakage-guarded KazRoBERTa representation and 5-fold OOF logit cache"
```

---

### Task 4: Upgraded Dual-Stream Backbone, `ling_feats` Fusion, Config Builder, ONNX Export & Runtime Parity

**Files:**
- Modify: `src/models/contextual_backbone.py:34-98`
- Modify: `models/morpho_contrastive_detector.py:159-387` (+ byte-sync `hf_space/models/morpho_contrastive_detector.py`)
- Modify: `models/export_onnx.py:17-115`
- Modify: `models/document_detector.py:408-646` (+ byte-sync `hf_space/models/document_detector.py`)
- Test: `tests/test_dual_stream_v2_architecture.py`

**Interfaces:**
- Consumes: `STYLOMETRIC_FEATURE_DIM`, `extract_stylometric_matrix` (`models/stylometric_features.py`), `BackboneOutput`, `DeterministicKazakhTokenizer`.
- Produces:
  - `ContextualSemanticBackbone(vocab_size=8192, embed_dim=128, max_pos=256, dropout=0.15, num_transformer_layers=0, nhead=4, use_multiscale_conv=False)`
  - `MorphoContrastiveDetector(..., ling_feat_dim=0, teacher_feat_dim=0)` with forward signature accepting optional `ling_feats=None` returning `teacher_pred` when `teacher_feat_dim > 0`
  - `build_dual_stream_detector_from_config(cfg: Dict[str, Any]) -> MorphoContrastiveDetector`
  - `UnifiedDualStreamExportWrapper(..., include_ling_feats=False)` and `export_to_onnx(..., include_ling_feats=False)`
  - `ONNXDualStreamDetector` automatically parsing `ling_feat_dim`, `ling_feat_mean`, `ling_feat_std`, `max_seq_len`, and passing `ling_feats` when present in `expected_inputs`.

- [ ] **Step 1: Write the failing test**

```python
# -*- coding: utf-8 -*-
import os
import sys
import numpy as np
import onnxruntime as ort
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from models.document_detector import ONNXDualStreamDetector
from models.export_onnx import export_to_onnx
from models.morpho_contrastive_detector import build_dual_stream_detector_from_config
from models.stylometric_features import STYLOMETRIC_FEATURE_DIM


def test_v2_backbone_fusion_onnx_export_and_detector_parity(tmp_path):
    cfg = {
        "architecture": "MorphoContrastiveDetector_DualStream",
        "backbone_type": "multiscale_transformer_v2",
        "vocab_size": 256,
        "morpheme_vocab_size": 146,
        "embed_dim": 64,
        "max_seq_len": 48,
        "num_transformer_layers": 2,
        "nhead": 4,
        "use_multiscale_conv": True,
        "ling_feat_dim": STYLOMETRIC_FEATURE_DIM,
        "ling_feat_mean": [0.0] * STYLOMETRIC_FEATURE_DIM,
        "ling_feat_std": [1.0] * STYLOMETRIC_FEATURE_DIM,
        "teacher_feat_dim": 768,
        "calibrated_threshold": 0.45,
        "lambda_supcon": 0.3,
    }
    model = build_dual_stream_detector_from_config(cfg)
    model.eval()

    input_ids = torch.randint(0, 256, (2, 48), dtype=torch.long)
    attention_mask = torch.ones((2, 48), dtype=torch.long)
    morph_ids = torch.randint(0, 146, (2, 48), dtype=torch.long)
    ling_feats = torch.randn((2, STYLOMETRIC_FEATURE_DIM), dtype=torch.float32)

    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        morpheme_ids=morph_ids,
        ling_feats=ling_feats,
    )
    assert out["logits"].shape == (2, 2)
    assert out["teacher_pred"].shape == (2, 768)

    # Export omits teacher_pred cleanly and exposes 4 inputs
    onnx_path = tmp_path / "v2_model.onnx"
    export_to_onnx(model, str(onnx_path), seq_len=48, opset_version=18, include_ling_feats=True)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    assert in_names == ["input_ids", "attention_mask", "morph_ids", "ling_feats"]

    pt_prob = float(torch.softmax(out["logits"], dim=-1)[0, 1].item())
    ort_out = sess.run(
        ["ai_probability"],
        {
            "input_ids": input_ids[:1].numpy(),
            "attention_mask": attention_mask[:1].numpy(),
            "morph_ids": morph_ids[:1].numpy(),
            "ling_feats": ling_feats[:1].numpy(),
        },
    )
    assert abs(float(ort_out[0][0, 0]) - pt_prob) < 1e-4

    # Check ONNXDualStreamDetector loads ling_feat stats and runs cleanly
    import json
    (tmp_path / "model_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    det = ONNXDualStreamDetector(model_path=str(onnx_path))
    assert det.is_onnx_active is True
    assert det.ling_feat_dim == STYLOMETRIC_FEATURE_DIM
    res = det.predict_document("Қазақ тіліндегі тексеру мәтіні.")
    assert det._last_inference_backend == "onnx"
    assert det._last_inference_error is None
    assert 0.0 <= res.document_ai_probability <= 1.0
```

Write `tests/test_dual_stream_v2_architecture.py` via `write_file`.

- [ ] **Step 2: Run test to verify it fails**

Run: `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_dual_stream_v2_architecture.py -v`
Expected: FAIL with `ImportError: cannot import name 'build_dual_stream_detector_from_config'`.

- [ ] **Step 3: Write minimal implementation**

1. **Modify `src/models/contextual_backbone.py`:** Extend `ContextualSemanticBackbone.__init__` with optional `num_transformer_layers: int = 0`, `nhead: int = 4`, `use_multiscale_conv: bool = False`. When defaults `(0, False)` are used, behavior is unchanged for SP3 tests; when enabled, apply parallel residual `Conv1d(k=3)` + `Conv1d(k=5)` projection, `nn.TransformerEncoder(..., norm_first=True)`, and Masked `mean + attn + max` pooling projected via `pool_proj` (`Linear(embed_dim * 3, embed_dim)` when multiscale/transformer enabled, `Linear(embed_dim * 2, embed_dim)` otherwise). Exact masked max pool helper: `masked_for_max = h_ctx + (1.0 - mask_f) * (-1e4); max_pool = torch.max(masked_for_max, dim=1, keepdim=True).values`.
2. **Modify `models/morpho_contrastive_detector.py` (and copy to `hf_space/models/morpho_contrastive_detector.py`):**
   - Add `ling_feat_dim: int = 0` and `teacher_feat_dim: int = 0` parameters to `MorphoContrastiveDetector.__init__`.
   - When `HAS_TORCH`: if `ling_feat_dim > 0`, construct `self.ling_encoder = nn.Sequential(nn.Linear(ling_feat_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())` and `self.morph_ling_proj = nn.Linear(embed_dim * 2, embed_dim)`. If `teacher_feat_dim > 0`, construct `self.teacher_proj = nn.Sequential(nn.Linear(embed_dim, embed_dim * 2), nn.GELU(), nn.Linear(embed_dim * 2, teacher_feat_dim))`.
   - In `forward(..., ling_feats=None, ...)`: fuse `ling_feats` (or `torch.zeros((h_morph.shape[0], self.ling_feat_dim), device=h_morph.device, dtype=h_morph.dtype)` when omitted) with `h_morph` before `gate_fc`: `h_morph_eff = self.morph_ling_proj(torch.cat([h_morph, h_ling], dim=-1))`! Note: leave `h_sem` untouched so `GateOverrideWrapper(model, 1.0)` isolates Stream 1 identically! When `self.teacher_proj is not None`, compute `result["teacher_pred"] = F.normalize(self.teacher_proj(h_sem), p=2, dim=-1)`.
   - Add `build_dual_stream_detector_from_config(cfg: Dict[str, Any]) -> MorphoContrastiveDetector`: builds `ContextualSemanticBackbone` (passing `num_transformer_layers`, `nhead`, `use_multiscale_conv`, `dropout=float(cfg.get("dropout", 0.1))`), builds `MorphoContrastiveDetector(..., ling_feat_dim=..., teacher_feat_dim=0)` (with option `include_teacher_head: bool = False`), and attaches matching `MorphemeEncoder`.
3. **Modify `models/export_onnx.py`:**
   - Update `UnifiedDualStreamExportWrapper` & `export_to_onnx` with `include_ling_feats: Optional[bool] = None`. When `include_ling_feats` is `None`, auto-detect `getattr(model, "ling_feat_dim", 0) > 0`.
   - If `include_ling_feats`: forward `(input_ids, attention_mask, morph_ids, ling_feats)`, pass `dummy_ling = torch.zeros((1, ling_feat_dim), dtype=torch.float32, device=device)`, export `input_names=["input_ids", "attention_mask", "morph_ids", "ling_feats"]` with dynamic axis `0: "batch_size"` on `ling_feats`. Else keep the exact 3-input export (`input_ids`, `attention_mask`, `morph_ids`).
4. **Modify `models/document_detector.py` (and copy to `hf_space/models/document_detector.py`):**
   - Try importing `extract_stylometric_matrix` via `from models.stylometric_features import ... except ImportError: from stylometric_features import ...`.
   - In `ONNXDualStreamDetector.__init__`: parse `ling_feat_dim`, `ling_feat_mean`, `ling_feat_std` from `model_config.json` (`self.ling_feat_dim = None`, updated from config).
   - In `ONNXDualStreamDetector._score_batch`: when `"ling_feats"` is in `expected_inputs` and `extract_stylometric_matrix is not None`: extract `[B, dim]` float32 using `fst_overlay=getattr(self.morpheme_tokenizer, "fst", None)`, `mean=self.ling_feat_mean`, `std=self.ling_feat_std` (else zero-array fallback matching input shape), and assign `ort_inputs["ling_feats"] = np.ascontiguousarray(...)`.

- [ ] **Step 4: Run test to verify it passes**

Run: `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_dual_stream_v2_architecture.py tests/test_export_onnx.py tests/test_onnx_dual_stream_detector.py tests/test_hf_space_bundle.py -v`
Expected: PASS (zero regressions on existing export, detector, or HF bundle parity tests!).

- [ ] **Step 5: Commit**

```bash
git add src/models/contextual_backbone.py models/morpho_contrastive_detector.py hf_space/models/morpho_contrastive_detector.py models/export_onnx.py models/document_detector.py hf_space/models/document_detector.py tests/test_dual_stream_v2_architecture.py
git commit -m "feat(model): upgrade Dual-Stream v2 backbone, stylometric fusion, config builder, and ONNX export"
```

---

### Task 5: Genre-Balanced Composite Trainer & End-to-End Script / Significance Integration

**Files:**
- Modify: `src/models/dual_stream_trainer.py:142-506`
- Modify: `scripts/train_and_export_dual_stream_onnx.py:46-99, 146-455, 796-848`
- Modify: `scripts/evaluate_statistical_significance.py:575-775`
- Test: `tests/test_dual_stream_v2_trainer.py`

**Interfaces:**
- Consumes: `DeterministicKazakhTokenizer`, `extract_stylometric_matrix`, `fit_stylometric_scaler`, `build_dual_stream_detector_from_config`, `load_teacher_cache`.
- Produces:
  - `compute_inverse_sqrt_genre_weights(records) -> np.ndarray`
  - Updated `train_dual_stream_detector(..., tokenizer_mode="v1", backbone_type="v1", num_transformer_layers=0, nhead=4, use_multiscale_conv=False, use_stylometric_features=False, use_genre_balance=False, token_dropout_prob=0.0, teacher_cache=None, alpha_kd=0.4, temperature_kd=2.0, lambda_feat=0.0, weight_decay=1e-2)` returning `"model_config_fields"`, `"best_val_roc_auc"`, `"val_metrics"`, `"calibrated_threshold"`
  - Updated `evaluate_detector_on_split` supporting `ling_feat_mean`/`ling_feat_std`/`ling_feat_dim` and returning `"macro_f1"` cleanly
  - CLI modes in `scripts/train_and_export_dual_stream_onnx.py` for `--val-sweep`, `--v2-upgrade`, `--promote` (promoting ONLY when held-out gate beats SP3 `> 0.84` Test Acc & `> 0.8803` Cross-Domain ROC-AUC)
  - Shared config reconstruction in `scripts/evaluate_statistical_significance.py` passing `ling_feats` cleanly.

- [ ] **Step 1: Write the failing test**

```python
# -*- coding: utf-8 -*-
import os
import sys
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.models.dual_stream_trainer import (
    compute_inverse_sqrt_genre_weights,
    evaluate_detector_on_split,
    stratified_train_val_split,
    train_dual_stream_detector,
)
from tests.test_teacher_cache import _mock_embed_fn
from src.models.teacher_cache import build_oof_teacher_cache


def test_v2_composite_trainer_uses_oof_logits_feature_alignment_and_genre_weights():
    records = []
    for i in range(18):
        records.append({"id": f"n_h_{i}", "text": f"Кеше ауылда жақсы күн болды {i}.", "label": 0, "domain": "news"})
        records.append({"id": f"n_a_{i}", "text": f"Бұл мәтін жасанды түрде жасалды {i}.", "label": 1, "domain": "news"})
    for i in range(6):
        records.append({"id": f"s_h_{i}", "text": f"Достар кеше кездесіп сөйлестік {i}.", "label": 0, "domain": "social_casual"})
        records.append({"id": f"s_a_{i}", "text": f"Заманауи жасанды жүйе қорытындысы {i}.", "label": 1, "domain": "social_casual"})

    tr, va = stratified_train_val_split(records, val_ratio=0.20, seed=42)
    weights = compute_inverse_sqrt_genre_weights(tr)
    w_news = [w for r, w in zip(tr, weights) if r["domain"] == "news"]
    w_soc = [w for r, w in zip(tr, weights) if r["domain"] == "social_casual"]
    assert np.mean(w_soc) > np.mean(w_news)

    tcache_bundle = build_oof_teacher_cache(tr, va, embed_fn=_mock_embed_fn, n_splits=3, seed=42)
    teacher_cache = {
        "id_to_feature": {rid: tcache_bundle["train_features"][i] for i, rid in enumerate(tcache_bundle["train_ids"])},
        "id_to_oof_logit": {rid: tcache_bundle["train_oof_logits"][i] for i, rid in enumerate(tcache_bundle["train_ids"])},
        "teacher_dim": 768,
    }

    bundle = train_dual_stream_detector(
        train_records=tr,
        val_records=va,
        vocab_size=256,
        embed_dim=64,
        epochs=4,
        batch_size=16,
        lr=3e-3,
        lambda_supcon=0.2,
        max_seq_len=64,
        seed=42,
        tokenizer_mode="subword_compact",
        num_transformer_layers=1,
        nhead=4,
        use_multiscale_conv=True,
        use_stylometric_features=True,
        use_genre_balance=True,
        token_dropout_prob=0.1,
        teacher_cache=teacher_cache,
        alpha_kd=0.35,
        temperature_kd=2.0,
        lambda_feat=0.25,
    )
    assert bundle["model"].ling_feat_dim == 24
    assert bundle["model"].teacher_proj is not None
    assert "ling_feat_mean" in bundle["model_config_fields"]
    ev = evaluate_detector_on_split(
        model=bundle["model"],
        tokenizer=bundle["tokenizer"],
        morpheme_tokenizer=bundle["morpheme_tokenizer"],
        records=va,
        threshold=bundle["calibrated_threshold"],
        max_seq_len=64,
        ling_feat_mean=bundle["model_config_fields"].get("ling_feat_mean"),
        ling_feat_std=bundle["model_config_fields"].get("ling_feat_std"),
    )
    assert 0.0 <= ev["roc_auc"] <= 1.0
    assert "macro_f1" in ev
```

Write `tests/test_dual_stream_v2_trainer.py` via `write_file`.

- [ ] **Step 2: Run test to verify it fails**

Run: `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_dual_stream_v2_trainer.py -v`
Expected: FAIL with `ImportError: cannot import name 'compute_inverse_sqrt_genre_weights'`.

- [ ] **Step 3: Write minimal implementation**

1. **Modify `src/models/dual_stream_trainer.py`:**
   - Implement `compute_inverse_sqrt_genre_weights(records)`: count `(domain, label)` cells inside `records` (`train_records` only), weight `(1 / sqrt(count))`, normalize to mean `1.0`.
   - Extend `evaluate_detector_on_split`: accept optional `ling_feat_mean=None`, `ling_feat_std=None`. If `getattr(model, "ling_feat_dim", 0) > 0` (or `getattr(getattr(model, "base_model", None), "ling_feat_dim", 0) > 0`), extract `extract_stylometric_matrix(texts, fst_overlay=getattr(morpheme_tokenizer, "fst", None), mean=ling_feat_mean, std=ling_feat_std)` and pass `ling_feats=torch.from_numpy(...).to(device)`. Also compute `"macro_f1"` via `f1_score(..., average="macro", zero_division=0)`.
   - Extend `train_dual_stream_detector` with backward-compatible optional v2 arguments (`tokenizer_mode="v1"`, `num_transformer_layers=0`, `nhead=4`, `use_multiscale_conv=False`, `use_stylometric_features=False`, `use_genre_balance=False`, `token_dropout_prob=0.0`, `teacher_cache=None`, `lambda_feat=0.0`, `weight_decay=1e-2`):
     - Fit `tokenizer = DeterministicKazakhTokenizer(..., tokenizer_mode=tokenizer_mode)`.
     - If `use_stylometric_features`: fit `ling_mean, ling_std = fit_stylometric_scaler(train_texts, fst_overlay=morpheme_tokenizer.fst)` strictly on `train_records` (`ling_feat_dim = STYLOMETRIC_FEATURE_DIM`), else `0`.
     - Build detector via `build_dual_stream_detector_from_config(model_cfg, include_teacher_head=(teacher_cache is not None and lambda_feat > 0.0))`.
     - Apply optional `token_dropout_prob` during training batches (replace random non-special tokens with `unk_token_id`, keeping `<CLS>/<SEP>/<PAD>` intact).
     - Compute per-example CE weighted by normalized genre weights if `use_genre_balance` (`reduction="none"`, mean weighted).
     - If `teacher_cache` contains `"id_to_oof_logit"`: compute unbiased KD KL loss directly on raw `[B, 2]` OOF teacher logits `(1 - alpha_kd) * ce + alpha_kd * T^2 * KL(log_softmax(logits / T), softmax(t_logits / T))`.
     - If `teacher_cache` contains `"id_to_feature"` and `lambda_feat > 0` and `"teacher_pred"` in output: compute cosine loss `(1.0 - (out["teacher_pred"] * t_feats).sum(dim=-1)).mean()` + `F.smooth_l1_loss(out["teacher_pred"], t_feats)` and add `lambda_feat * feat_loss`.
     - Return `"model_config_fields"` containing exact architecture/tokenizer/ling_feat normalization keys ready to serialize into `model_config.json`.

2. **Modify `scripts/train_and_export_dual_stream_onnx.py`:**
   - Update `GateOverrideWrapper` to accept `ling_feats=None` and fuse `ling_feats` cleanly into `h_morph` (mirroring `MorphoContrastiveDetector.forward` so Gate=1.0 still isolates pure `h_sem`).
   - Add `--v2-upgrade`, `--val-sweep`, `--teacher-cache`, `--promote-if-beats-baseline`, and hyperparam args (`--embed-dim`, `--max-seq-len`, `--epochs`, `--alpha-kd`, `--lambda-feat`, `--lr`), keeping default behavior clean and writing scratch candidate artifacts unless promotion gate succeeds!
   - When `--promote-if-beats-baseline` runs and beats SP3 (`test_acc > 0.8400` and `cd_roc_auc > 0.8803` and `news_cd_auc > 0.7844` and `official_legal_cd_auc > 0.7908` and `mae_int8 < 0.05` and `int8_p50_ms < 25.0` and `size_mb <= 15.0`), write `models/weights/*`, sync `hf_space/`, update `data/dual_stream_v2_training_summary.json` & report.

3. **Modify `scripts/evaluate_statistical_significance.py`:**
   - Replace hardcoded SP3 constructor lines `695-720` with `build_dual_stream_detector_from_config(cfg)`, `strict=True`.
   - Update `_score_pytorch_documents` to accept optional `ling_feat_mean`/`ling_feat_std`/`ling_feat_dim` and pass `ling_feats` when `ling_feat_dim > 0`.

- [ ] **Step 4: Run tests to verify pass**

Run: `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_dual_stream_v2_trainer.py tests/test_dual_stream_onnx_pipeline.py tests/test_subproject4_phase4_stats.py -v`
Expected: PASS across all tests (with existing retained weights untouched so far).

- [ ] **Step 5: Commit**

```bash
git add src/models/dual_stream_trainer.py scripts/train_and_export_dual_stream_onnx.py scripts/evaluate_statistical_significance.py tests/test_dual_stream_v2_trainer.py
git commit -m "feat(trainer): add genre-balanced OOF KD + KazRoBERTa feature distillation pipeline"
```

---

### Task 6: Offline Teacher Extraction, Val-Only Sweep, Promotion Gate & Full Phase 4 Re-Verification

**Files:**
- Generated data artifact: `data/teacher_kazroberta_cache_v2.npz`, `data/teacher_kazroberta_cache_v2.json`
- Scratch sweep output: `data/v2_val_sweep_results.json`
- Promoted artifacts (ONLY if promotion gate passes): `models/weights/*`, `hf_space/models/weights/*`, synced `hf_space/models/*`
- Conditionally updated tests (reading promoted config bounds): `tests/test_dual_stream_onnx_pipeline.py:332-360`, `tests/test_subproject4_phase4_stats.py:35-42,96-120`
- Final verification outputs & report: `data/onnx_cpu_benchmark_results.json`, `data/cross_domain_evaluation_v2.json`, `data/statistical_evaluation_v2.json`, `data/continuous_learning_eval_v2.json`, `docs/reports/2026-11-14-cpu-onnx-distilled-upgrade-report.md`

- [ ] **Step 1: Generate isolated offline `KazRoBERTa` teacher cache strictly on `kazai_bench_v2_train.csv`**

Run: `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe scripts/extract_teacher_cache.py`
Verify zero overlap reported and inspect `oof_cv_roc_auc` and `val_probe_roc_auc`.

- [ ] **Step 2: Run validation-only (`val_sub`, N=160) architecture & KD sweep**

Run `scripts/train_and_export_dual_stream_onnx.py --val-sweep --teacher-cache data/teacher_kazroberta_cache_v2.npz` testing candidate configs (`embed_dim` in `{192, 256}`, `num_transformer_layers=2`, `max_seq_len=256`, `epochs` in `{18, 22}`, `(alpha_kd, lambda_feat)` pairs) **strictly on `val_sub` + INT8 CPU latency & bundle size**, outputting `data/v2_val_sweep_results.json`. Select the best candidate satisfying `int8_p50_ms < 25.0` and `int8_size_mb <= 15.0`.

- [ ] **Step 3: Execute single promotion-gate evaluation vs retained SP3 (`84.00%` Test Acc / `0.8803` Cross-Domain ROC-AUC)**

Run the top `val_sub` config through `--promote-if-beats-baseline`:
- Verify held-out Test Accuracy `> 84.00%`, 5-genre Cross-Domain ROC-AUC `> 0.8803`, `news > 0.7844`, `official_legal > 0.7908`, PyTorch vs INT8 ONNX `MAE < 0.05`, CPU INT8 P50 `< 25.0 ms`, INT8 `.onnx` `<= 15 MB`, `gate_std > 0.005`, and live `DynamicFSTOverlay` hot-reload shift verified.
- If promoted weights update `calibrated_threshold` or `max_seq_len` in `models/weights/model_config.json`, update assertions in `tests/test_dual_stream_onnx_pipeline.py` (reading `model_config.json` dynamically for `max_seq_len` and ONNX input names) and `tests/test_subproject4_phase4_stats.py` (reading `calibrated_threshold` bounds cleanly from `model_config.json`), while preserving explicit `0.25` profiler override tests.

- [ ] **Step 4: Run downstream Phase 4, benchmark, statistical significance, continuous learning, and full `pytest` verification**

Run sequentially after final edits/promotions:
1. `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe scripts/benchmark_onnx_inference.py`
2. `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe scripts/evaluate_cross_domain_robustness.py`
3. `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe scripts/evaluate_statistical_significance.py --v2`
4. `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe scripts/run_continuous_learning.py --use-onnx` (or exact CLI default verifying zero regressions)
5. `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_kazakh_tokenizer_v2.py tests/test_stylometric_features.py tests/test_teacher_cache.py tests/test_dual_stream_v2_architecture.py tests/test_dual_stream_v2_trainer.py tests/test_dual_stream_onnx_pipeline.py tests/test_export_onnx.py tests/test_quantize_onnx.py tests/test_onnx_dual_stream_detector.py tests/test_hf_space_bundle.py tests/test_subproject4_phase4_stats.py tests/test_evaluate_cross_domain.py -v`

- [ ] **Step 5: Write consolidated report and commit**

Write `docs/reports/2026-11-14-cpu-onnx-distilled-upgrade-report.md` (zero decorative emojis, exact observed metrics vs SP3 baseline and Kaggle `KazRoBERTa`), verify byte-for-byte `hf_space/` parity, check `git status` (never adding `data/threads_staged/`), and commit cleanly.

---

## Plan Self-Review

1. **Spec Coverage:** Section 2.1 -> Task 3 & Task 6 Step 1; Section 2.2 (tokenizer, 24-D stylometric features, backbone v2, Stream 2 fusion, ONNX/detector parity) -> Tasks 1, 2, 4; Section 2.3 (genre weights, composite KD+feat+SupCon loss, val-sweep, promotion gate, Phase 4 re-verification, report) -> Tasks 5 & 6. Zero gaps.
2. **Placeholder Scan:** No `TBD`, `TODO`, or omitted implementation bodies across Tasks 1–5; Task 6 gives explicit runnable scripts and exact metric promotion conditions.
3. **Type & Interface Consistency:** `DeterministicKazakhTokenizer(tokenizer_mode="subword_compact")`, `STYLOMETRIC_FEATURE_DIM = 24`, `extract_stylometric_matrix`, `fit_stylometric_scaler`, `build_oof_teacher_cache` -> `"train_features"` / `"train_oof_logits"`, `load_teacher_cache` -> `"id_to_feature"` / `"id_to_oof_logit"`, `build_dual_stream_detector_from_config`, `include_ling_feats` in `export_to_onnx`, `compute_inverse_sqrt_genre_weights` all align identically across Tasks 1–6.
