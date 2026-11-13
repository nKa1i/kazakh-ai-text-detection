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
