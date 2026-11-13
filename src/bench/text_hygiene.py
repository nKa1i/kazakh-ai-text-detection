# -*- coding: utf-8 -*-
"""
src/bench/text_hygiene.py: Deterministic text hygiene, emoji removal, Kazakh Cyrillic
script purity validation, and cryptographic SHA-256 deduplication.
"""

import hashlib
import os
import re
import unicodedata
import urllib.request
from typing import Any, Dict, List, Optional, Set

# Matches Supplementary Multilingual Plane emojis, dingbats, variation selectors, and box symbols
_EMOJI_AND_SYMBOL_RE = re.compile(
    "["
    "\U00010000-\U0010ffff"
    "\u2600-\u27bf"
    "\ufe00-\ufe0f"
    "\u200b-\u200f"
    "\ufffd"
    "]+",
    flags=re.UNICODE,
)

# Matches CJK ideographs (e.g., Qwen token leakage)
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")

# Kazakh-specific Cyrillic characters (ә, і, ң, ғ, ү, ұ, қ, ө, һ)
_KAZAKH_SPECIFIC_CHARS = set("әіңғүұқөһӘІҢҒҮҰҚӨҺ")

# Standard + Kazakh Cyrillic letters
_CYRILLIC_RE = re.compile(r"[а-яёәіңғүұқөһА-ЯЁӘІҢҒҮҰҚӨҺ]")
_ALPHA_RE = re.compile(r"[a-zA-Zа-яёәіңғүұқөһА-ЯЁӘІҢҒҮҰҚӨҺ]")

# Common Kazakh function words / suffixes for short sentences that happen not to have diacritics
_KAZAKH_COMMON_WORDS = {
    "және", "үшін", "бірақ", "туралы", "дейін", "кейін", "сияқты",
    "екен", "болды", "болады", "керек", "менің", "оның", "біздің",
    "жақсы", "өте", "көп", "адам", "жұмыс", "мектеп", "қала",
}


def strip_emojis_and_control_chars(text: str) -> str:
    """Removes all decorative emojis, variation selectors, and excess whitespace."""
    if not text or not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    cleaned = _EMOJI_AND_SYMBOL_RE.sub("", text)
    cleaned = re.sub(r"^\[\d+\]\s*", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def is_valid_kazakh_text(
    text: str,
    min_chars: int = 30,
    min_cyrillic_ratio: float = 0.70,
) -> bool:
    """
    Verifies that a text is authentic Kazakh Cyrillic prose without CJK token leakage
    or pure Russian text contamination.
    """
    cleaned = strip_emojis_and_control_chars(text)
    if len(cleaned) < min_chars:
        return False

    if _CJK_RE.search(cleaned):
        return False

    if "(Translation:" in cleaned or "Орыс тілінде:" in cleaned or "Орыс тілінен:" in cleaned:
        return False

    alpha_chars = _ALPHA_RE.findall(cleaned)
    if not alpha_chars:
        return False

    cyr_chars = _CYRILLIC_RE.findall(cleaned)
    if (len(cyr_chars) / len(alpha_chars)) < min_cyrillic_ratio:
        return False

    has_kaz_char = any(ch in _KAZAKH_SPECIFIC_CHARS for ch in cleaned)
    if has_kaz_char:
        return True

    words = {w.lower() for w in re.findall(r"[а-яёәіңғүұқөһА-ЯЁӘІҢҒҮҰҚӨҺ]+", cleaned)}
    return bool(words.intersection(_KAZAKH_COMMON_WORDS))


def compute_normalized_sha256(text: str) -> str:
    """Computes SHA-256 hash on lowercase, whitespace-normalized, emoji-stripped text."""
    cleaned = strip_emojis_and_control_chars(text).lower()
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


def deduplicate_records(
    records: List[Dict[str, Any]],
    seen_hashes: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Deduplicates a list of dictionaries containing a 'text' field using normalized
    SHA-256 hashes. Mutates `seen_hashes` if provided so cross-split exclusion works.
    """
    active_seen = seen_hashes if seen_hashes is not None else set()
    unique_out: List[Dict[str, Any]] = []

    for rec in records:
        if not isinstance(rec, dict):
            continue
        raw_text = rec.get("text")
        if not (isinstance(raw_text, str) and raw_text.strip()):
            continue
        cleaned_text = strip_emojis_and_control_chars(raw_text)
        if not cleaned_text:
            continue
        h = compute_normalized_sha256(cleaned_text)
        if h in active_seen:
            continue
        active_seen.add(h)
        new_rec = dict(rec)
        new_rec["text"] = cleaned_text
        new_rec["sha256"] = h
        unique_out.append(new_rec)

    return unique_out


def fetch_cached_range_file(
    cache_dir: str,
    filename: str,
    url: str,
    max_bytes: int,
    offline: bool = False,
    timeout: int = 25,
) -> str:
    """
    Ensures a remote dataset slice is cached locally using an HTTP Range request.
    Handles truncated trailing lines from range slicing and preserves UTF-8 data.
    """
    os.makedirs(cache_dir, exist_ok=True)
    target_path = os.path.join(cache_dir, filename)
    if os.path.isfile(target_path) and os.path.getsize(target_path) > 100:
        return target_path
    if offline:
        return target_path

    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "KazAIBench/2.0",
                "Range": f"bytes=0-{max_bytes}",
            },
        )
        raw_bytes = urllib.request.urlopen(req, timeout=timeout).read()
        text_data = raw_bytes.decode("utf-8", errors="ignore")
        # Drop potentially truncated final line from Range byte slice
        lines = text_data.splitlines()
        if len(lines) > 2:
            text_data = "\n".join(lines[:-1]) + "\n"
        with open(target_path, "w", encoding="utf-8") as f:
            f.write(text_data)
    except Exception:
        pass
    return target_path

