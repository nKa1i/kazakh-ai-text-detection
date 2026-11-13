# Sub-Project 3: Dual-Stream Model Training, Kaggle T4 Ablation & True ONNX Export Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train the Dual-Stream Morphological & Semantic Contrastive Detector (`MorphoContrastiveDetector`) on the non-circular `KazAI-Bench v2` training split ($N=1,600$), generate and execute the 5-stage `KazRoBERTa` + `MorphemeEncoder` ablation kernel for Kaggle Dual T4 GPUs, export and quantize the unified dual-stream ONNX graph (`models/weights/model.onnx` and `models/weights/model_quantized.onnx`), wire deterministic tokenization into `ONNXDualStreamDetector`, and verify that real neural ONNX inference (`is_onnx_active == True`) replaces the silent heuristic fallback.

**Architecture:**
1. `src/models/kazakh_tokenizer.py` provides `DeterministicKazakhTokenizer`, a `PYTHONHASHSEED`-invariant Kazakh lexical + suffix 3/4-gram + word bigram + `zlib.crc32` tokenizer fitted strictly on `data/kazai_bench_v2_train.csv` and persisted to `models/weights/vocab.json`.
2. `src/models/contextual_backbone.py` provides `ContextualSemanticBackbone(nn.Module)`, a multi-scale contextual encoder (token + positional embeddings, depthwise 1D local contextual convolution, attention pooling + masked mean pooling) exposing `.last_hidden_state` for `MorphoContrastiveDetector` (`models/morpho_contrastive_detector.py`).
3. `src/models/dual_stream_trainer.py` and `scripts/train_and_export_dual_stream_onnx.py` orchestrate:
   - Stratified 90/10 train/validation splitting on `data/kazai_bench_v2_train.csv` ($N=1,600$) with zero access to `test.csv` or `cross_domain.json`.
   - Self-contained Kaggle Dual-T4 5-stage `KazRoBERTa` ablation & teacher distillation kernel generation (`kaggle_runner/kernels/dual_stream_trainer/`).
   - Multi-task `CE + SupCon` (+ optional teacher KL distillation) training of `MorphoContrastiveDetector`, validation-only Youden's $J$ threshold calibration, PyTorch checkpoint saving (`models/weights/dual_stream_best.pt`), FP32 ONNX export (`models/weights/model.onnx`), and dynamic INT8 quantization (`models/weights/model_quantized.onnx` and `hf_space/models/weights/model_quantized.onnx`).
   - Automatic loading of `DeterministicKazakhTokenizer` and `model_config.json` inside `ONNXDualStreamDetector` (`models/document_detector.py`).

**Tech Stack:** Python 3.12 (`C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe`), `torch` (2.15.0+cpu locally; CUDA on Kaggle T4), `onnx`, `onnxruntime`, `scikit-learn`, `numpy`, `scipy`, `pytest`.

**Global Constraints:**
- Zero decorative emojis in any Python file, test, prompt, JSON/CSV artifact, Kaggle kernel, or Markdown report.
- Never modify `aist2026/paper.tex` or any `thesis/chapters/*.tex` file in Sub-Project 3.
- Strictly zero data leakage from `data/kazai_bench_v2_test.csv` or `data/kazai_bench_v2_cross_domain.json` into vocabulary construction, model training, or threshold calibration.

---

### Task 1: Deterministic Kazakh Tokenizer, Multi-Scale Contextual Semantic Backbone & `ONNXDualStreamDetector` Wiring

**Files:**
- Create: `src/models/__init__.py`
- Create: `src/models/kazakh_tokenizer.py`
- Create: `src/models/contextual_backbone.py`
- Modify: `models/document_detector.py`
- Create: `tests/test_dual_stream_onnx_pipeline.py`

**Interfaces:**
- Produces:
  - `DeterministicKazakhTokenizer` (`fit_on_texts`, `encode_text`, `batch_encode`, `__call__`, `save`, `load`)
  - `ContextualSemanticBackbone(vocab_size: int = 8192, embed_dim: int = 128, max_pos: int = 256, dropout: float = 0.15)`
- Modifies:
  - `ONNXDualStreamDetector` in `models/document_detector.py` to use `DeterministicKazakhTokenizer` (or `zlib.crc32` deterministic hashing when no vocabulary file is loaded) instead of Python's salted `hash()`, and to auto-load `models/weights/vocab.json` and `models/weights/model_config.json` when using default model paths.

- [ ] **Step 1: Write failing unit tests for `DeterministicKazakhTokenizer`, `ContextualSemanticBackbone`, and deterministic `ONNXDualStreamDetector._tokenize_text` in `tests/test_dual_stream_onnx_pipeline.py`**

Create `tests/test_dual_stream_onnx_pipeline.py`:
```python
# -*- coding: utf-8 -*-
"""
tests/test_dual_stream_onnx_pipeline.py: End-to-end TDD test suite for Sub-Project 3
(DeterministicKazakhTokenizer, ContextualSemanticBackbone, Kaggle T4 Dual-Stream Trainer,
and True ONNX FP32/INT8 Export & Inference).
"""

import csv
import json
import os
import sys
import numpy as np
import pytest
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.models.kazakh_tokenizer import DeterministicKazakhTokenizer
from src.models.contextual_backbone import ContextualSemanticBackbone
from models.morpho_contrastive_detector import MorphoContrastiveDetector, MorphemeEncoder
from models.document_detector import ONNXDualStreamDetector


def test_deterministic_kazakh_tokenizer_is_crc32_stable_and_fits_train_texts(tmp_path):
    sample_texts = [
        "Қазақстанның білім және ғылым жүйесінде жаңа реформалар жүзеге асырылуда.",
        "Бұл кітаптың мазмұны өте қызықты, оқырмандарға кеңес беремін.",
        "Алматы қаласындағы қоғамдық көлік бағыттары жаңартылды.",
    ]
    tok = DeterministicKazakhTokenizer(vocab_size=256, max_length=32)
    tok.fit_on_texts(sample_texts)

    vocab_path = tmp_path / "vocab.json"
    tok.save(str(vocab_path))
    assert vocab_path.is_file()

    tok_loaded = DeterministicKazakhTokenizer.load(str(vocab_path))
    assert tok_loaded.vocab_size == tok.vocab_size
    assert tok_loaded.vocab == tok.vocab

    # Encode known and unseen Kazakh words deterministically
    query = "Қазақстанның ғарыштық бағдарламасы мен беймәлімсөз123 дамуда."
    out_np = tok_loaded([query], max_length=24, return_tensors="np")
    out_pt = tok_loaded([query], max_length=24, return_tensors="pt")

    assert out_np["input_ids"].shape == (1, 24)
    assert out_np["attention_mask"].shape == (1, 24)
    assert np.all(out_np["input_ids"] >= 0)
    assert np.all(out_np["input_ids"] < tok.vocab_size)
    assert np.array_equal(out_np["input_ids"], out_pt["input_ids"].numpy())

    # Unseen token must map via deterministic zlib.crc32 in [4, vocab_size - 1]
    unseen_id_1 = tok_loaded._hash_unseen_token("беймәлімсөз999")
    unseen_id_2 = tok_loaded._hash_unseen_token("беймәлімсөз999")
    assert unseen_id_1 == unseen_id_2
    assert 4 <= unseen_id_1 < tok.vocab_size


def test_contextual_semantic_backbone_integrates_with_morpho_contrastive_detector():
    vocab_size = 200
    morph_vocab_size = 64
    embed_dim = 64
    batch_size = 4
    seq_len = 24

    backbone = ContextualSemanticBackbone(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        max_pos=64,
        dropout=0.1,
    )
    detector = MorphoContrastiveDetector(
        roberta_model=backbone,
        morpheme_vocab_size=morph_vocab_size,
        embed_dim=embed_dim,
        proj_dim=32,
        lambda_supcon=0.4,
    )
    detector.morph_encoder = MorphemeEncoder(
        vocab_size=morph_vocab_size,
        embed_dim=embed_dim,
        num_layers=1,
        nhead=4,
        dim_feedforward=128,
        max_pos=64,
    )

    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.long)
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)
    morph_ids = torch.randint(0, morph_vocab_size, (batch_size, seq_len), dtype=torch.long)
    labels = torch.tensor([0, 1, 0, 1], dtype=torch.long)

    out = detector(
        input_ids=input_ids,
        attention_mask=attention_mask,
        morpheme_ids=morph_ids,
        labels=labels,
    )
    assert out["logits"].shape == (batch_size, 2)
    assert out["gate"].shape == (batch_size, embed_dim)
    assert out["proj"].shape == (batch_size, 32)
    assert "loss" in out and out["loss"].requires_grad

    out["loss"].backward()
    grad_norms = [p.grad.norm().item() for p in detector.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and any(g > 0.0 for g in grad_norms)


def test_onnx_dual_stream_detector_fallback_tokenization_is_deterministic():
    det = ONNXDualStreamDetector(model_path="non_existent.onnx", max_seq_len=16, vocab_size=500)
    texts = ["Қазақ тіліндегі сынақ сөйлем.", "Екінші сөйлем тексеру үшін."]
    ids_1, mask_1 = det._tokenize_text(texts)
    ids_2, mask_2 = det._tokenize_text(texts)
    assert np.array_equal(ids_1, ids_2)
    assert np.array_equal(mask_1, mask_2)
    # Verify exact CRC32 determinism for first word "қазақ" or "Қазақ"
    assert ids_1.shape == (2, 16)
```

- [ ] **Step 2: Run pytest to verify the new tests fail**

Run: `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_dual_stream_onnx_pipeline.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.models'`

- [ ] **Step 3: Implement `src/models/__init__.py`, `src/models/kazakh_tokenizer.py`, `src/models/contextual_backbone.py`, and update `models/document_detector.py`**

Create `src/models/__init__.py`:
```python
# -*- coding: utf-8 -*-
"""
src/models: Dual-stream neural components, deterministic Kazakh tokenizer,
and ONNX training/export utilities for Sub-Project 3.
"""

from src.models.kazakh_tokenizer import DeterministicKazakhTokenizer
from src.models.contextual_backbone import ContextualSemanticBackbone

__all__ = [
    "DeterministicKazakhTokenizer",
    "ContextualSemanticBackbone",
]
```

Create `src/models/kazakh_tokenizer.py`:
```python
# -*- coding: utf-8 -*-
"""
src/models/kazakh_tokenizer.py: Deterministic Kazakh lexical, bigram, and
agglutinative suffix 3/4-gram tokenizer with CRC32 unseen-token hashing.
Operates without requiring HuggingFace `transformers` or `tokenizers` at runtime.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
import zlib
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Union

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

_TOKEN_RE = re.compile(r"[а-яёәіңғүұқөһa-z0-9]+|[.,!?;:\-«»()]", re.IGNORECASE | re.UNICODE)

SPECIAL_TOKENS: Dict[str, int] = {
    "<PAD>": 0,
    "<CLS>": 1,
    "<SEP>": 2,
    "<UNK>": 3,
}


class DeterministicKazakhTokenizer:
    """
    Deterministic multi-granularity tokenizer for Kazakh AI text detection.

    Extracts:
      1. Lowercased lexical words and punctuation tokens.
      2. Agglutinative 3-gram and 4-gram word suffixes (`{w[-3:]}$`, `{w[-4:]}$`)
         and 3-gram prefixes (`^{w[:3]}`).
      3. Adjacent lexical bigrams (`{w_i}_{w_{i+1}}`).
      4. Deterministic `zlib.crc32` bucket IDs in `[4, vocab_size - 1]` for unseen words.
    """

    def __init__(
        self,
        vocab: Optional[Dict[str, int]] = None,
        vocab_size: int = 8192,
        max_length: int = 128,
    ) -> None:
        self.vocab_size = max(32, int(vocab_size))
        self.max_length = max(8, int(max_length))
        if vocab is not None:
            self.vocab = dict(vocab)
            self.vocab_size = max(self.vocab_size, len(self.vocab))
        else:
            self.vocab = dict(SPECIAL_TOKENS)

        self.pad_token_id = self.vocab.get("<PAD>", 0)
        self.cls_token_id = self.vocab.get("<CLS>", 1)
        self.sep_token_id = self.vocab.get("<SEP>", 2)
        self.unk_token_id = self.vocab.get("<UNK>", 3)

    def _extract_features_from_text(self, text: str) -> List[str]:
        if not text or not isinstance(text, str):
            return []
        norm = unicodedata.normalize("NFC", text).lower()
        words = _TOKEN_RE.findall(norm)
        features: List[str] = []
        for idx, w in enumerate(words):
            features.append(w)
            if len(w) >= 3 and w.isalpha():
                features.append(f"{w[-3:]}$")
            if len(w) >= 4 and w.isalpha():
                features.append(f"{w[-4:]}$")
            if idx + 1 < len(words):
                features.append(f"{w}_{words[idx + 1]}")
        return features

    def fit_on_texts(self, texts: Iterable[str]) -> "DeterministicKazakhTokenizer":
        """
        Builds deterministic vocabulary strictly from the provided training texts.
        Sorts ties lexicographically so vocabulary indices are 100% deterministic.
        """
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
                    counter[f"^{w[:3]}"] += 1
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

    def _hash_unseen_token(self, token: str) -> int:
        bucket_span = max(1, self.vocab_size - len(SPECIAL_TOKENS))
        crc = zlib.crc32(token.encode("utf-8")) & 0xFFFFFFFF
        return int(crc % bucket_span) + len(SPECIAL_TOKENS)

    def encode_text(self, text: str, max_length: Optional[int] = None) -> List[int]:
        limit = int(max_length) if max_length is not None else self.max_length
        if not text or not isinstance(text, str):
            return [self.cls_token_id, self.sep_token_id]

        norm = unicodedata.normalize("NFC", text).lower()
        words = _TOKEN_RE.findall(norm)
        seq: List[int] = [self.cls_token_id]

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

    def batch_encode(
        self,
        texts: List[str],
        max_length: Optional[int] = None,
        return_tensors: str = "np",
    ) -> Dict[str, Any]:
        limit = int(max_length) if max_length is not None else self.max_length
        b = len(texts)
        input_ids = np.full((b, limit), self.pad_token_id, dtype=np.int64)
        attention_mask = np.zeros((b, limit), dtype=np.int64)

        for i, t in enumerate(texts):
            seq = self.encode_text(t, max_length=limit)
            length = min(len(seq), limit)
            input_ids[i, :length] = seq[:length]
            attention_mask[i, :length] = 1

        if return_tensors == "pt" and HAS_TORCH and torch is not None:
            return {
                "input_ids": torch.from_numpy(input_ids),
                "attention_mask": torch.from_numpy(attention_mask),
            }
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

    def __call__(
        self,
        texts: Union[str, List[str]],
        padding: bool = True,
        truncation: bool = True,
        max_length: Optional[int] = None,
        return_tensors: Optional[str] = "np",
    ) -> Dict[str, Any]:
        if isinstance(texts, str):
            batch_texts = [texts]
        else:
            batch_texts = list(texts)
        return self.batch_encode(
            batch_texts,
            max_length=max_length,
            return_tensors=return_tensors or "np",
        )

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "tokenizer_type": "DeterministicKazakhTokenizer",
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
        )
```

Create `src/models/contextual_backbone.py`:
```python
# -*- coding: utf-8 -*-
"""
src/models/contextual_backbone.py: Multi-scale contextual semantic encoder (Stream 1)
for MorphoContrastiveDetector. Combines token and positional embeddings, local
depthwise contextual 1D convolution, and attention + masked mean pooling.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BackboneOutput:
    """HuggingFace-compatible output wrapper exposing .last_hidden_state."""
    last_hidden_state: torch.Tensor


class ContextualSemanticBackbone(nn.Module):
    """
    Stream 1 Contextual Semantic Encoder compatible with MorphoContrastiveDetector
    and ONNX opset 18 dynamic-axis tracing.

    Computes:
      1. Token + clamped positional embeddings in R^{B x L x embed_dim}.
      2. Contextual 1D convolution (kernel_size=3) + residual connection.
      3. Masked attention-weighted pooling concatenated with masked mean pooling,
         projected into index [:, 0, :] of `.last_hidden_state` as h_sem.
    """

    def __init__(
        self,
        vocab_size: int = 8192,
        embed_dim: int = 128,
        max_pos: int = 256,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embed_dim = int(embed_dim)
        self.max_pos = int(max_pos)
        self.dropout_rate = float(dropout)

        self.tok_emb = nn.Embedding(self.vocab_size, self.embed_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(self.max_pos, self.embed_dim)
        self.emb_drop = nn.Dropout(self.dropout_rate)

        self.conv_local = nn.Conv1d(
            in_channels=self.embed_dim,
            out_channels=self.embed_dim,
            kernel_size=3,
            padding=1,
        )
        self.attn_score = nn.Linear(self.embed_dim, 1)
        self.pool_proj = nn.Sequential(
            nn.Linear(self.embed_dim * 2, self.embed_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
            nn.LayerNorm(self.embed_dim),
        )
        self.seq_norm = nn.LayerNorm(self.embed_dim)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> BackboneOutput:
        seq_len = input_ids.shape[1]
        pos = (
            torch.arange(seq_len, device=input_ids.device, dtype=torch.long)
            .unsqueeze(0)
            .clamp(max=self.max_pos - 1)
        )
        h = self.emb_drop(self.tok_emb(input_ids) + self.pos_emb(pos))

        if attention_mask is not None:
            mask_f = attention_mask.unsqueeze(-1).to(h.dtype)
        else:
            mask_f = torch.ones_like(h[:, :, :1])

        h_masked = h * mask_f
        h_conv = F.gelu(self.conv_local(h_masked.transpose(1, 2)).transpose(1, 2))
        h_ctx = self.seq_norm((h_masked + h_conv) * mask_f)

        denom = torch.clamp(mask_f.sum(dim=1, keepdim=True), min=1.0)
        mean_pool = h_ctx.sum(dim=1, keepdim=True) / denom

        raw_scores = self.attn_score(h_ctx)
        masked_scores = raw_scores + (1.0 - mask_f) * (-1e4)
        attn_weights = torch.softmax(masked_scores, dim=1)
        attn_pool = (h_ctx * attn_weights).sum(dim=1, keepdim=True)

        cls_summary = self.pool_proj(torch.cat([mean_pool, attn_pool], dim=-1))
        state = torch.cat([cls_summary, h_ctx[:, 1:, :]], dim=1)
        return BackboneOutput(last_hidden_state=state)
```

In `models/document_detector.py`, update `ONNXDualStreamDetector`:
1. Import `zlib`, `json`, and `DeterministicKazakhTokenizer` safely.
2. In `ONNXDualStreamDetector.__init__`, when `resolved_path` is found and `model_path is None` (or when `model_config.json` / `vocab.json` sit in the same directory as `resolved_path` and caller did not explicitly override `raw_tokenizer` / `vocab_size` / `morpheme_vocab_size`):
   - Load `model_config.json` from `os.path.dirname(resolved_path)` if present:
     - If `vocab_size is None`: set `self.vocab_size = int(cfg["vocab_size"])`.
     - If `morpheme_vocab_size is None`: set `self.morpheme_vocab_size = int(cfg["morpheme_vocab_size"])`.
     - If `model_path is None` and `abs(self.calibrated_threshold - 0.9980) < 1e-6` and `"calibrated_threshold"` in `cfg`: set `self.calibrated_threshold = float(cfg["calibrated_threshold"])` and update `self.aggregator.calibrated_threshold = self.calibrated_threshold`.
   - Load `vocab.json` from `os.path.dirname(resolved_path)` into `self.raw_tokenizer = DeterministicKazakhTokenizer.load(vocab_path)` if `self.raw_tokenizer is None` and `os.path.isfile(vocab_path)`.
3. In `ONNXDualStreamDetector._tokenize_text`, replace `(abs(hash(w)) % 1000) + 1` in the fallback loop with:
   ```python
   mod_base = max(10, (self.vocab_size - 4) if self.vocab_size is not None else 1000)
   crc = zlib.crc32(w.lower().encode("utf-8")) & 0xFFFFFFFF
   input_ids[i, j] = int(crc % mod_base) + 1
   ```
   so fallback tokenization is 100% deterministic across processes.

- [ ] **Step 4: Run pytest to verify Task 1 tests and existing ONNX detector tests pass**

Run:
`C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_dual_stream_onnx_pipeline.py tests/test_onnx_dual_stream_detector.py tests/test_export_onnx.py tests/test_quantize_onnx.py -v`
Expected: PASS

- [ ] **Step 5: Commit Task 1**

```powershell
git add src/models/__init__.py src/models/kazakh_tokenizer.py src/models/contextual_backbone.py models/document_detector.py tests/test_dual_stream_onnx_pipeline.py
git commit -m "feat(models): add deterministic Kazakh tokenizer, contextual semantic backbone, and CRC32 ONNX tokenization"
```

---

### Task 2: Kaggle Dual-T4 5-Stage `KazRoBERTa` Ablation Kernel & Dual-Stream Training Engine

**Files:**
- Create: `src/models/dual_stream_trainer.py`
- Create: `kaggle_runner/kernels/dual_stream_trainer/kernel.py` (generated by `generate_dual_stream_kaggle_kernel`)
- Create: `kaggle_runner/kernels/dual_stream_trainer/kernel-metadata.json` (generated by `generate_dual_stream_kaggle_kernel`)
- Modify: `src/models/__init__.py`
- Modify: `tests/test_dual_stream_onnx_pipeline.py`

**Interfaces:**
- Produces in `src/models/dual_stream_trainer.py`:
  - `stratified_train_val_split(records: List[Dict[str, Any]], val_ratio: float = 0.10, seed: int = 42) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]`
  - `generate_dual_stream_kaggle_kernel(root_dir: str) -> Dict[str, str]`
  - `train_dual_stream_detector(train_records: List[Dict[str, Any]], val_records: List[Dict[str, Any]], vocab_size: int = 8192, embed_dim: int = 128, epochs: int = 8, batch_size: int = 64, lr: float = 3e-3, lambda_supcon: float = 0.3, max_seq_len: int = 128, seed: int = 42, teacher_probs: Optional[Dict[str, float]] = None) -> Dict[str, Any]`
  - `evaluate_detector_on_split(model: Any, tokenizer: DeterministicKazakhTokenizer, morpheme_tokenizer: Any, records: List[Dict[str, Any]], threshold: float = 0.5, max_seq_len: int = 128) -> Dict[str, Any]`

- [ ] **Step 1: Append failing tests for `stratified_train_val_split`, `generate_dual_stream_kaggle_kernel`, and `train_dual_stream_detector` to `tests/test_dual_stream_onnx_pipeline.py`**

Append to `tests/test_dual_stream_onnx_pipeline.py`:
```python
from src.models.dual_stream_trainer import (
    evaluate_detector_on_split,
    generate_dual_stream_kaggle_kernel,
    stratified_train_val_split,
    train_dual_stream_detector,
)


def test_stratified_train_val_split_preserves_genre_and_class_balance():
    with open(os.path.join(REPO_ROOT, "data", "kazai_bench_v2_train.csv"), "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    train_sub, val_sub = stratified_train_val_split(rows, val_ratio=0.10, seed=42)
    assert len(train_sub) + len(val_sub) == len(rows)
    assert len(val_sub) == 160
    assert len(train_sub) == 1440

    # Zero overlap by sha256 or id
    train_ids = {r["id"] for r in train_sub}
    val_ids = {r["id"] for r in val_sub}
    assert len(train_ids & val_ids) == 0

    # Equal human and AI in both splits
    assert sum(1 for r in train_sub if int(r["label"]) == 0) == sum(1 for r in train_sub if int(r["label"]) == 1)
    assert sum(1 for r in val_sub if int(r["label"]) == 0) == sum(1 for r in val_sub if int(r["label"]) == 1)


def test_generate_dual_stream_kaggle_kernel_creates_valid_t4_files():
    paths = generate_dual_stream_kaggle_kernel(REPO_ROOT)
    assert os.path.isfile(paths["kernel_py"])
    assert os.path.isfile(paths["metadata_json"])

    with open(paths["kernel_py"], "r", encoding="utf-8") as f:
        code = f.read()
    assert "MorphoContrastiveDetector" in code
    assert "kz-transformers/kaz-roberta-conversational" in code
    assert "kazai_bench_v2_5stage_ablation.json" in code

    with open(paths["metadata_json"], "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["enable_gpu"] is True


def test_train_dual_stream_detector_mini_fixture_reduces_loss():
    fixture_records = []
    for i in range(20):
        fixture_records.append({
            "id": f"h_{i}",
            "text": f"Кеше біз достарымызбен Алматыдағы жаңа кітапханаға бардық, кітаптар өте ұнады {i}.",
            "label": 0,
            "domain": "social_casual",
        })
        fixture_records.append({
            "id": f"a_{i}",
            "text": f"Заманауи цифрлық технологиялар мемлекеттік басқару жүйесінің тиімділігін арттырады {i}.",
            "label": 1,
            "domain": "social_casual",
        })
    tr, va = stratified_train_val_split(fixture_records, val_ratio=0.20, seed=42)
    bundle = train_dual_stream_detector(
        train_records=tr,
        val_records=va,
        vocab_size=256,
        embed_dim=32,
        epochs=3,
        batch_size=16,
        lr=5e-3,
        max_seq_len=32,
        seed=42,
    )
    assert "model" in bundle
    assert "tokenizer" in bundle
    assert "calibrated_threshold" in bundle
    assert len(bundle["history"]) == 3
    assert bundle["history"][-1]["train_loss"] <= bundle["history"][0]["train_loss"]
```

- [ ] **Step 2: Run pytest to verify the new Task 2 tests fail**

Run: `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_dual_stream_onnx_pipeline.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.models.dual_stream_trainer'`

- [ ] **Step 3: Implement `src/models/dual_stream_trainer.py` and generate `kaggle_runner/kernels/dual_stream_trainer/`**

Implement `src/models/dual_stream_trainer.py` containing:
1. `stratified_train_val_split(records, val_ratio=0.10, seed=42)`:
   - Groups records by `(domain_or_genre, int(label))`.
   - Within each `(genre, label)` bucket, deterministically shuffles with `random.Random(seed)` and allocates `k_val = max(1, round(len(bucket) * val_ratio))` (matching `k_val` equally between `label=0` and `label=1` per genre so both `train` and `val` maintain exact 50/50 human/AI balance per genre).
2. `train_dual_stream_detector(...)`:
   - Fits `DeterministicKazakhTokenizer(vocab_size=vocab_size, max_length=max_seq_len)` strictly on `[r["text"] for r in train_records]`.
   - Instantiates `MorphemeTokenizer()` (`api/morpheme_tokenizer.py`), `ContextualSemanticBackbone(vocab_size=vocab_size, embed_dim=embed_dim, max_pos=max(256, max_seq_len))`, and `MorphoContrastiveDetector` (`models/morpho_contrastive_detector.py`) with `MorphemeEncoder(vocab_size=morph_vocab_size, embed_dim=embed_dim, num_layers=1, nhead=4, dim_feedforward=embed_dim*2, max_pos=max(256, max_seq_len))`.
   - Trains for `epochs` using `AdamW(lr=lr, weight_decay=1e-2)` and cosine/linear learning rate decay on multi-task `CE + lambda_supcon * SupCon` loss (plus optional KL distillation if `teacher_probs` dictionary mapping record `id -> prob_ai` is provided).
   - Evaluates on `val_records` after each epoch, retaining the best validation ROC-AUC model state (`copy.deepcopy(model.state_dict())`) and computing the validation-only Youden's $J$ optimal decision threshold (`calibrated_threshold`, clamped to `[0.25, 0.75]`).
3. `evaluate_detector_on_split(...)`:
   - Runs inference in evaluation mode on `records` and returns comprehensive metrics (`roc_auc`, `f1_calibrated`, `accuracy_calibrated`, `f1_05`, `accuracy_05`, `fpr_calibrated`, `fnr_calibrated`, `eer`, `gate_mean`, `gate_std`, `per_genre`, and `probabilities`).
4. `generate_dual_stream_kaggle_kernel(root_dir)`:
   - Compresses `data/kazai_bench_v2_train.csv`, `data/kazai_bench_v2_test.csv`, and `data/kazai_bench_v2_cross_domain.json` via `zlib` + `base64` and writes `kaggle_runner/kernels/dual_stream_trainer/kernel.py` and `kernel-metadata.json` (`id: "dauletanekesh/kazakh-gpu-runner-nb"`, `enable_gpu: true`, `enable_internet: true`, `machine_shape: "NvidiaTeslaT4"`, `accelerator: "gpu_t4_x2"`).
   - The kernel trains the 5-stage `kz-transformers/kaz-roberta-conversational` ablation suite (`KazRoBERTa Pure`, `KazRoBERTa + Hybrid FST`, `Single-Stream SupCon`, `Dual-Stream CE-Only`, `Morpho-SupCon Dual-Stream Full`) on the 90/10 train/val split of `kazai_bench_v2_train.csv` and writes `kazai_bench_v2_5stage_ablation.json` and `teacher_logits_v2.json`.

- [ ] **Step 4: Run pytest to verify Task 2 tests pass**

Run: `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_dual_stream_onnx_pipeline.py -v`
Expected: PASS

- [ ] **Step 5: Commit Task 2**

```powershell
git add src/models/__init__.py src/models/dual_stream_trainer.py kaggle_runner/kernels/dual_stream_trainer/kernel.py kaggle_runner/kernels/dual_stream_trainer/kernel-metadata.json tests/test_dual_stream_onnx_pipeline.py
git commit -m "feat(models): add dual-stream trainer and Kaggle T4 5-stage KazRoBERTa ablation kernel"
```

---

### Task 3: End-to-End Dual-Stream Training, True ONNX FP32/INT8 Export, Artifact Verification & Provenance Report

**Files:**
- Create: `scripts/train_and_export_dual_stream_onnx.py`
- Modify: `src/audit/artifact_verifier.py`
- Modify: `tests/test_claims_auditor.py`
- Modify: `tests/test_dual_stream_onnx_pipeline.py`
- Create: `models/weights/dual_stream_best.pt` (generated by CLI)
- Create: `models/weights/model.onnx` (generated by CLI)
- Create: `models/weights/model_quantized.onnx` (generated by CLI)
- Create: `hf_space/models/weights/model_quantized.onnx` (generated by CLI)
- Create: `models/weights/vocab.json` (generated by CLI)
- Create: `models/weights/model_config.json` (generated by CLI)
- Create: `data/dual_stream_v2_training_summary.json` (generated by CLI)
- Create: `docs/reports/2026-11-12-subproject3-dual-stream-onnx-report.md` (generated by CLI)

**Interfaces:**
- Produces in `scripts/train_and_export_dual_stream_onnx.py`:
  - `run_dual_stream_training_and_onnx_export(root_dir: str, epochs: int = 8, seed: int = 42) -> Dict[str, Any]`
  - `render_subproject3_markdown_report(summary: Dict[str, Any]) -> str`

- [ ] **Step 1: Append failing end-to-end ONNX export, active inference, and artifact audit tests to `tests/test_dual_stream_onnx_pipeline.py` and update `tests/test_claims_auditor.py`**

Append to `tests/test_dual_stream_onnx_pipeline.py`:
```python
import onnx
from src.audit.artifact_verifier import inspect_model_artifacts
from scripts.train_and_export_dual_stream_onnx import (
    render_subproject3_markdown_report,
    run_dual_stream_training_and_onnx_export,
)


def test_end_to_end_dual_stream_onnx_export_and_active_inference():
    summary_path = os.path.join(REPO_ROOT, "data", "dual_stream_v2_training_summary.json")
    if not os.path.isfile(summary_path):
        summary = run_dual_stream_training_and_onnx_export(REPO_ROOT, epochs=8, seed=42)
    else:
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)

    # 1. Verify ONNX and PyTorch weights exist on disk and pass schema check
    fp32_path = os.path.join(REPO_ROOT, "models", "weights", "model.onnx")
    int8_path = os.path.join(REPO_ROOT, "models", "weights", "model_quantized.onnx")
    hf_int8_path = os.path.join(REPO_ROOT, "hf_space", "models", "weights", "model_quantized.onnx")
    pt_path = os.path.join(REPO_ROOT, "models", "weights", "dual_stream_best.pt")
    vocab_path = os.path.join(REPO_ROOT, "models", "weights", "vocab.json")
    cfg_path = os.path.join(REPO_ROOT, "models", "weights", "model_config.json")

    for p in (fp32_path, int8_path, hf_int8_path, pt_path, vocab_path, cfg_path):
        assert os.path.isfile(p), f"Missing expected model artifact: {p}"

    onnx.checker.check_model(onnx.load(fp32_path))
    onnx.checker.check_model(onnx.load(int8_path))

    # 2. Verify ONNXDualStreamDetector is active by default (no heuristic fallback!)
    det = ONNXDualStreamDetector()
    assert det.is_onnx_active is True
    assert det.session is not None
    assert isinstance(det.raw_tokenizer, DeterministicKazakhTokenizer)

    # 3. Verify inspect_model_artifacts detects both ONNX weights and the Dual-Stream .pt checkpoint
    artifacts = inspect_model_artifacts(REPO_ROOT)
    assert artifacts["onnx_weights"]["models/weights/model_quantized.onnx"]["exists"] is True
    assert artifacts["onnx_weights"]["models/weights/model.onnx"]["exists"] is True
    assert artifacts["onnx_fallback_active_by_default"] is False
    ds_pt = artifacts["pytorch_checkpoints"]["models/weights/dual_stream_best.pt"]
    assert ds_pt["exists"] is True
    assert ds_pt["has_dual_stream_gate"] is True
    assert ds_pt["inferred_architecture"] == "MorphoContrastiveDetector_DualStream"

    # 4. Verify honest non-circular generalization metrics on held-out test and 5-genre cross-domain
    test_metrics = summary["evaluations"]["held_out_test"]
    cd_metrics = summary["evaluations"]["cross_domain_5genre"]
    assert 0.80 <= test_metrics["roc_auc"] <= 0.995
    assert 0.75 <= cd_metrics["roc_auc"] <= 0.995
    assert test_metrics["gate_std"] > 0.005
    assert cd_metrics["gate_std"] > 0.005

    # 5. Verify PyTorch vs INT8 ONNX parity and sub-25ms CPU latency
    parity = summary["onnx_parity_and_latency"]
    assert parity["mae_prob_pt_vs_fp32"] < 1e-4
    assert parity["mae_prob_pt_vs_int8"] < 0.05
    assert parity["int8_p50_ms"] < 25.0

    # 6. Verify Markdown report renders cleanly without decorative emojis
    md = render_subproject3_markdown_report(summary)
    assert "# Sub-Project 3: Dual-Stream Model Training & True ONNX Export Report" in md
```

Also update `test_inspect_model_artifacts_detects_missing_onnx_and_parses_pt_zip` in `tests/test_claims_auditor.py` so that:
- Missing ONNX fallback detection is tested deterministically on `tmp_path` (`inspect_model_artifacts(str(tmp_path))["onnx_fallback_active_by_default"] is True`), AND
- On `REPO_ROOT`, it verifies `output/best_ours_morpho_verifier.pt` (`MorphoVerifier_SingleStream_NLI`) and checks `result["onnx_fallback_active_by_default"] == (not any(v["exists"] for v in result["onnx_weights"].values()))`.

- [ ] **Step 2: Run pytest to verify the new Task 3 test fails**

Run: `C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_dual_stream_onnx_pipeline.py::test_end_to_end_dual_stream_onnx_export_and_active_inference -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.train_and_export_dual_stream_onnx'`

- [ ] **Step 3: Update `src/audit/artifact_verifier.py` and implement `scripts/train_and_export_dual_stream_onnx.py`**

1. In `src/audit/artifact_verifier.py`:
   - Add `"models/weights/dual_stream_best.pt"` to `pt_rel_paths`.
   - Broaden key prefix extraction in `inspect_model_artifacts` to also match `arg.startswith("roberta.")`, `arg.startswith("morph_encoder.")`, `arg.startswith("gate_fc.")`, and `arg.startswith("projection_head.")`.
   - Update `has_encoder = any(k.startswith("encoder.") or k.startswith("roberta.") for k in tensor_keys)` and `has_dual_stream_gate = any(k.startswith("gate") or k.startswith("fst_encoder") or k.startswith("morph_encoder") or k.startswith("supcon") or k.startswith("projection_head") for k in tensor_keys)`.
2. Implement `scripts/train_and_export_dual_stream_onnx.py`:
   - Loads `data/kazai_bench_v2_train.csv` ($N=1,600$), splits 90/10 into `train_sub` ($N=1,440$) and `val_sub` ($N=160$) via `stratified_train_val_split`.
   - Loads Kaggle T4 teacher logits (`kaggle_runner/output/dual_stream_v2/teacher_logits_v2.json`) if present on disk.
   - Trains `MorphoContrastiveDetector` (`vocab_size=8192`, `embed_dim=128`, `epochs=8`, `batch_size=64`, `lr=3e-3`, `lambda_supcon=0.3`, `max_seq_len=128`, `seed=42`).
   - Saves `models/weights/dual_stream_best.pt` (`torch.save(model.state_dict(), pt_path)`), `models/weights/vocab.json`, and `models/weights/model_config.json`.
   - Exports FP32 ONNX (`models/weights/model.onnx`) via `export_to_onnx(..., seq_len=128, opset_version=18)` and INT8 quantized ONNX (`models/weights/model_quantized.onnx` and `hf_space/models/weights/model_quantized.onnx`) via `quantize_onnx_model`.
   - Evaluates the trained detector on `val_sub` ($N=160$), held-out `data/kazai_bench_v2_test.csv` ($N=400$), and 5-genre `data/kazai_bench_v2_cross_domain.json` ($N=500$), plus single-stream ablations (`Semantic-Only Gate=1.0`, `Morphology-Only Gate=0.0`, `Dual-Stream CE-Only lambda_supcon=0.0`, `Dual-Stream Morpho-SupCon Full lambda_supcon=0.3`).
   - Measures CPU inference latency (`P50`, `P90`, `P99` ms) and numerical parity (`mae_prob_pt_vs_fp32`, `mae_prob_pt_vs_int8`) across 100 test chunks.
   - Writes `data/dual_stream_v2_training_summary.json` and `docs/reports/2026-11-12-subproject3-dual-stream-onnx-report.md`.

- [ ] **Step 4: Run `scripts/train_and_export_dual_stream_onnx.py` and the full verification test suite**

Run:
```powershell
C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe scripts/train_and_export_dual_stream_onnx.py
C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_dual_stream_onnx_pipeline.py tests/test_onnx_dual_stream_detector.py tests/test_export_onnx.py tests/test_quantize_onnx.py tests/test_kazai_bench_v2.py tests/test_claims_auditor.py -v
```
Expected: All tests PASS.

- [ ] **Step 5: Commit Task 3**

```powershell
git add src/audit/artifact_verifier.py tests/test_claims_auditor.py tests/test_dual_stream_onnx_pipeline.py scripts/train_and_export_dual_stream_onnx.py models/weights/dual_stream_best.pt models/weights/model.onnx models/weights/model_quantized.onnx hf_space/models/weights/model_quantized.onnx models/weights/vocab.json models/weights/model_config.json data/dual_stream_v2_training_summary.json
git add -f docs/reports/2026-11-12-subproject3-dual-stream-onnx-report.md
git commit -m "feat(models): train dual-stream detector on KazAI-Bench v2 and export active FP32/INT8 ONNX weights"
```
