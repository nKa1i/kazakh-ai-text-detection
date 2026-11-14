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
      2. Agglutinative 3-gram and 4-gram word suffixes (`{w[-3:]}$`, `{w[-4:]}$`).
      3. Adjacent lexical bigrams (`{w_i}_{w_{i+1}}`).
      4. Deterministic `zlib.crc32` bucket IDs in `[4, vocab_size - 1]` for unseen words.
    """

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
                        for n in (2, 3, 4, 5, 6):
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

            if len(self.vocab) - len(SPECIAL_TOKENS) < word_budget:
                rem_words = sorted(word_counts.items(), key=lambda kv: (-kv[1], kv[0]))
                for tok, _ in rem_words:
                    if len(self.vocab) - len(SPECIAL_TOKENS) >= word_budget or len(self.vocab) >= self.vocab_size:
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

    def _hash_unseen_token(self, token: str) -> int:
        bucket_span = max(1, self.vocab_size - len(SPECIAL_TOKENS))
        crc = zlib.crc32(token.encode("utf-8")) & 0xFFFFFFFF
        return int(crc % bucket_span) + len(SPECIAL_TOKENS)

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
