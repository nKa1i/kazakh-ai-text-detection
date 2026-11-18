# -*- coding: utf-8 -*-
"""
src/bench/formal_augmentation.py: Zero-leakage length-matched formal/administrative
training augmentation and hard length-matched formal validation builder.

Addresses the severe length confounder in KazAI-Bench v2 `official_legal` training rows
(where pre-LLM Leipzig human rows are 7-31 words while LLM outputs are 32-169 words)
exclusively using unused hash- and 6-gram-isolated local corpora.
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from src.bench.human_harvester import harvest_human_corpora
from src.bench.multi_llm_builder import assemble_non_template_ai_pool
from src.bench.text_hygiene import (
    compute_normalized_sha256,
    is_valid_kazakh_text,
    strip_emojis_and_control_chars,
)


ADMIN_FORMAL_PATTERN = re.compile(
    r"(?:мемлекет\w*|үкімет\w*|министр\w*|әкім\w*|парламент\w*|бұйрық\w*|"
    r"шешім\w*|ереже\w*|бағдарлама\w*|ведомств\w*|департамент\w*|сала\w*|"
    r"құжат\w*|реттеу\w*|талап\w*|міндет\w*|тәртіп\w*|қадағала\w*|салық\w*|"
    r"бюджет\w*|заң\w*|құқық\w*|қаулы\w*|кодекс\w*|жарғы\w*|сот\w*|"
    r"прокурор\w*|норматив\w*|өкілет\w*|жауапкершілік\w*|ресми)",
    re.IGNORECASE,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[а-яёәіңғүұқөһa-z0-9\-]+", re.IGNORECASE)


def is_formal_kazakh_text(text: str) -> bool:
    """Returns True when text matches Kazakh formal, legal, or administrative vocabulary."""
    if not text or not isinstance(text, str):
        return False
    return bool(ADMIN_FORMAL_PATTERN.search(text))


def _word_tokens(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


def _extract_six_grams(text: str) -> Set[Tuple[str, ...]]:
    toks = _word_tokens(text)
    if len(toks) < 6:
        return set()
    return {tuple(toks[i : i + 6]) for i in range(len(toks) - 5)}


def _build_exclusion_index(
    root_dir: str,
    extra_exclude_records: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[Set[str], Set[Tuple[str, ...]]]:
    """
    Collects all existing dataset hashes (train/test/cross_domain + extra) and all
    6-word shingles from held-out `test.csv` and `cross_domain.json`.
    """
    all_used_hashes: Set[str] = set()
    heldout_shingles: Set[Tuple[str, ...]] = set()

    train_csv = os.path.join(root_dir, "data", "kazai_bench_v2_train.csv")
    if os.path.isfile(train_csv):
        with open(train_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                txt = row.get("text", "")
                if txt.strip():
                    all_used_hashes.add(compute_normalized_sha256(txt))

    test_csv = os.path.join(root_dir, "data", "kazai_bench_v2_test.csv")
    if os.path.isfile(test_csv):
        with open(test_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                txt = row.get("text", "")
                if txt.strip():
                    all_used_hashes.add(compute_normalized_sha256(txt))
                    heldout_shingles.update(_extract_six_grams(txt))

    cd_json = os.path.join(root_dir, "data", "kazai_bench_v2_cross_domain.json")
    if os.path.isfile(cd_json):
        with open(cd_json, "r", encoding="utf-8") as f:
            for row in json.load(f):
                txt = row.get("text", "")
                if txt.strip():
                    all_used_hashes.add(compute_normalized_sha256(txt))
                    heldout_shingles.update(_extract_six_grams(txt))

    if extra_exclude_records:
        for row in extra_exclude_records:
            txt = str(row.get("text", ""))
            if txt.strip():
                all_used_hashes.add(compute_normalized_sha256(txt))

    return all_used_hashes, heldout_shingles


def _is_isolated(
    text: str,
    used_hashes: Set[str],
    heldout_shingles: Set[Tuple[str, ...]],
) -> bool:
    h = compute_normalized_sha256(text)
    if h in used_hashes:
        return False
    shingles = _extract_six_grams(text)
    if shingles and not shingles.isdisjoint(heldout_shingles):
        return False
    return True


def _truncate_long_passage(text: str, min_words: int = 31, max_words: int = 165) -> str:
    """Keeps complete leading sentences up to `max_words` so length matches KazAI-Bench range."""
    cleaned = strip_emojis_and_control_chars(text)
    words = cleaned.split()
    if len(words) <= max_words:
        return cleaned
    sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    acc: List[str] = []
    count = 0
    for s in sents:
        wc = len(s.split())
        if count + wc <= max_words:
            acc.append(s)
            count += wc
        elif count >= min_words:
            break
    if count >= min_words and acc:
        return " ".join(acc)
    # Single very long sentence or clause: cut cleanly on whitespace + period
    truncated = " ".join(words[:max_words]).rstrip(",;:-")
    if not truncated.endswith((".", "!", "?")):
        truncated += "."
    return truncated


def _extract_short_sentence_variants(text: str, min_words: int = 8, max_words: int = 30) -> List[str]:
    """Extracts complete authentic Kazakh sentences in [min_words, max_words] without breaking clauses."""
    cleaned = strip_emojis_and_control_chars(text)
    sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    valid: List[str] = []
    for s in sents:
        wc = len(s.split())
        if min_words <= wc <= max_words and is_valid_kazakh_text(s, min_chars=30):
            valid.append(s)
    return valid


def _load_clean_unused_news_sum_formal(
    root_dir: str,
    used_hashes: Set[str],
    heldout_shingles: Set[Tuple[str, ...]],
) -> List[Dict[str, Any]]:
    """Loads Adaption-LLM unused summaries only if both summary and source doc have zero heldout overlap."""
    jsonl_path = os.path.join(root_dir, "data", "raw_corpora_cache", "news_sum_adapted.jsonl")
    if not os.path.isfile(jsonl_path):
        return []
    out: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            summary = strip_emojis_and_control_chars(str(rec.get("summary", "")))
            doc = strip_emojis_and_control_chars(str(rec.get("document", "")))
            if not summary or len(summary.split()) < 8:
                continue
            if not is_valid_kazakh_text(summary, min_chars=30):
                continue
            if not is_formal_kazakh_text(summary):
                continue
            if not _is_isolated(summary, used_hashes, heldout_shingles):
                continue
            if doc and not _is_isolated(doc, used_hashes, heldout_shingles):
                continue
            out.append({
                "text": summary,
                "domain": "official_legal",
                "label": 1,
                "generator": "Adaption-LLM-Kazakh",
                "source": "news_sum_adapted_unused",
            })
    return out


def _length_bucket(text: str, short_cutoff: int = 30) -> str:
    return "short" if len(text.split()) <= short_cutoff else "long"


def build_formal_legal_augmentation_pool(
    root_dir: str,
    train_sub_records: Optional[Sequence[Dict[str, Any]]] = None,
    val_sub_records: Optional[Sequence[Dict[str, Any]]] = None,
    target_val_formal_hard: int = 80,
    max_train_aug_pairs: int = 160,
    seed: int = 42,
    short_cutoff: int = 30,
    allowed_train_ai_domains: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Constructs two strictly disjoint zero-leakage datasets from unused local corpora:
      1. `val_formal_hard`: balanced length-matched (50% short <=30w, 50% long >30w; 50% human, 50% AI)
         diagnostic/validation benchmark strictly for val-only ablation (zero test/cd/train_sub overlap).
      2. `train_aug`: balanced length-debiased `official_legal` training augmentation records built to
         counteract the short-human / long-AI length bias in `train_sub` while keeping zero parent-document
         overlap with `val_formal_hard` and zero overlap with held-out sets.
    """
    root_dir = os.path.abspath(root_dir)
    rng = random.Random(seed)
    used_hashes, heldout_shingles = _build_exclusion_index(
        root_dir,
        extra_exclude_records=list(val_sub_records or []) + list(train_sub_records or []),
    )

    # 1. Gather raw unused Human official_legal parent documents
    hum_map = harvest_human_corpora(root_dir, offline=True)
    raw_hum = hum_map.get("official_legal", [])
    hum_parent_groups: List[Dict[str, Any]] = []
    seen_local_hashes: Set[str] = set()
    for rec in raw_hum:
        raw_txt = strip_emojis_and_control_chars(str(rec.get("text", "")))
        if not raw_txt or not is_valid_kazakh_text(raw_txt, min_chars=30):
            continue
        if not _is_isolated(raw_txt, used_hashes, heldout_shingles):
            continue
        txt = _truncate_long_passage(raw_txt, min_words=31, max_words=165)
        if not _is_isolated(txt, used_hashes, heldout_shingles):
            continue
        h = compute_normalized_sha256(txt)
        if h in seen_local_hashes:
            continue
        seen_local_hashes.add(h)
        hum_parent_groups.append({
            "parent_id": h[:16],
            "text": txt,
            "domain": "official_legal",
            "label": 0,
            "generator": "human",
            "source": str(rec.get("source", "legal_unused")),
            "bucket": _length_bucket(txt, short_cutoff=short_cutoff),
        })

    # 2. Gather raw unused Formal AI parent documents (Alpaca + Qwen + isolated Adaption)
    ai_map = assemble_non_template_ai_pool(root_dir, offline=True)
    raw_ai: List[Dict[str, Any]] = []
    for gen_recs in ai_map.values():
        raw_ai.extend(gen_recs)
    raw_ai.extend(_load_clean_unused_news_sum_formal(root_dir, used_hashes, heldout_shingles))

    ai_parent_groups: List[Dict[str, Any]] = []
    for rec in raw_ai:
        raw_txt = strip_emojis_and_control_chars(str(rec.get("text", "")))
        if not raw_txt or not is_valid_kazakh_text(raw_txt, min_chars=30):
            continue
        if not is_formal_kazakh_text(raw_txt):
            continue
        if not _is_isolated(raw_txt, used_hashes, heldout_shingles):
            continue
        txt = _truncate_long_passage(raw_txt, min_words=31, max_words=165)
        if not _is_isolated(txt, used_hashes, heldout_shingles):
            continue
        h = compute_normalized_sha256(txt)
        if h in seen_local_hashes:
            continue
        seen_local_hashes.add(h)
        shorts = [
            s for s in _extract_short_sentence_variants(raw_txt, min_words=8, max_words=short_cutoff)
            if _is_isolated(s, used_hashes, heldout_shingles) and compute_normalized_sha256(s) not in seen_local_hashes
        ]
        ai_parent_groups.append({
            "parent_id": h[:16],
            "text": txt,
            "short_variants": shorts,
            "domain": "official_legal",
            "label": 1,
            "generator": str(rec.get("generator", "formal_ai_unused")),
            "source": str(rec.get("source", rec.get("domain", "ai_unused"))),
            "orig_domain": str(rec.get("domain", rec.get("source", "ai_unused"))),
            "bucket": _length_bucket(txt, short_cutoff=short_cutoff),
        })

    # Deterministic group-level shuffle BEFORE splitting into val_formal_hard vs train_aug
    hum_short = [g for g in hum_parent_groups if g["bucket"] == "short"]
    hum_long = [g for g in hum_parent_groups if g["bucket"] == "long"]
    rng.shuffle(hum_short)
    rng.shuffle(hum_long)

    ai_short_orig = [g for g in ai_parent_groups if g["bucket"] == "short"]
    ai_long_orig = [g for g in ai_parent_groups if g["bucket"] == "long"]
    rng.shuffle(ai_short_orig)
    rng.shuffle(ai_long_orig)

    # Reserve val_formal_hard balanced 50/50 across class AND short/long buckets using disjoint parent_ids
    per_cell_val = max(1, int(target_val_formal_hard) // 4)
    val_formal_hard: List[Dict[str, Any]] = []
    val_parent_ids: Set[str] = set()
    used_val_hashes: Set[str] = set()

    def _make_record(item: Dict[str, Any], text_override: Optional[str], rec_id: str) -> Dict[str, Any]:
        t = text_override if text_override is not None else item["text"]
        return {
            "id": rec_id,
            "text": t,
            "domain": "official_legal",
            "label": int(item["label"]),
            "generator": str(item["generator"]),
            "parent_id": str(item["parent_id"]),
            "word_count": len(t.split()),
        }

    # Val Human Short & Long
    v_h_short = hum_short[:per_cell_val]
    v_h_long = hum_long[:per_cell_val]
    rem_hum_short = hum_short[per_cell_val:]
    rem_hum_long = hum_long[per_cell_val:]

    # Val AI Short (first native short AI groups, then short sentence variants from distinct long AI groups)
    v_ai_short: List[Tuple[Dict[str, Any], Optional[str]]] = []
    taken_ai_parents: Set[str] = set()
    for g in ai_short_orig:
        if len(v_ai_short) >= per_cell_val:
            break
        v_ai_short.append((g, None))
        taken_ai_parents.add(g["parent_id"])
    if len(v_ai_short) < per_cell_val:
        for g in ai_long_orig:
            if len(v_ai_short) >= per_cell_val:
                break
            if g["parent_id"] in taken_ai_parents or not g["short_variants"]:
                continue
            v_ai_short.append((g, g["short_variants"][0]))
            taken_ai_parents.add(g["parent_id"])

    # Val AI Long (from disjoint AI groups not already used for short val)
    v_ai_long: List[Dict[str, Any]] = []
    for g in ai_long_orig:
        if len(v_ai_long) >= per_cell_val:
            break
        if g["parent_id"] in taken_ai_parents:
            continue
        v_ai_long.append(g)
        taken_ai_parents.add(g["parent_id"])

    for idx, g in enumerate(v_h_short):
        r = _make_record(g, None, f"val_v7_legal_hs_{idx:04d}")
        val_formal_hard.append(r)
        val_parent_ids.add(g["parent_id"])
        used_val_hashes.add(compute_normalized_sha256(r["text"]))
    for idx, g in enumerate(v_h_long):
        r = _make_record(g, None, f"val_v7_legal_hl_{idx:04d}")
        val_formal_hard.append(r)
        val_parent_ids.add(g["parent_id"])
        used_val_hashes.add(compute_normalized_sha256(r["text"]))
    for idx, (g, txt_ov) in enumerate(v_ai_short):
        r = _make_record(g, txt_ov, f"val_v7_legal_as_{idx:04d}")
        val_formal_hard.append(r)
        val_parent_ids.add(g["parent_id"])
        used_val_hashes.add(compute_normalized_sha256(r["text"]))
    for idx, g in enumerate(v_ai_long):
        r = _make_record(g, None, f"val_v7_legal_al_{idx:04d}")
        val_formal_hard.append(r)
        val_parent_ids.add(g["parent_id"])
        used_val_hashes.add(compute_normalized_sha256(r["text"]))

    # 3. Inspect existing train_sub `official_legal` length counts to actively balance lengths!
    base_h_short = base_h_long = base_a_short = base_a_long = 0
    for rec in (train_sub_records or []):
        if str(rec.get("domain", "")).strip() == "official_legal":
            b = _length_bucket(str(rec.get("text", "")), short_cutoff=short_cutoff)
            lbl = int(rec.get("label", 0))
            if lbl == 0 and b == "short":
                base_h_short += 1
            elif lbl == 0:
                base_h_long += 1
            elif lbl == 1 and b == "short":
                base_a_short += 1
            else:
                base_a_long += 1

    # Remaining AI candidates strictly disjoint from `val_parent_ids`
    allowed_ai_set = {str(d).strip() for d in allowed_train_ai_domains if str(d).strip()} if allowed_train_ai_domains else None
    rem_ai_short_candidates: List[Tuple[Dict[str, Any], Optional[str]]] = []
    used_train_hashes: Set[str] = set(used_val_hashes)
    for g in ai_short_orig:
        if g["parent_id"] in val_parent_ids:
            continue
        if allowed_ai_set is not None and str(g.get("orig_domain", g.get("source", ""))).strip() not in allowed_ai_set:
            continue
        h = compute_normalized_sha256(g["text"])
        if h not in used_train_hashes:
            rem_ai_short_candidates.append((g, None))
            used_train_hashes.add(h)
    rem_ai_long_candidates: List[Dict[str, Any]] = []
    for g in ai_long_orig:
        if g["parent_id"] in val_parent_ids:
            continue
        if allowed_ai_set is not None and str(g.get("orig_domain", g.get("source", ""))).strip() not in allowed_ai_set:
            continue
        h = compute_normalized_sha256(g["text"])
        if h not in used_train_hashes:
            rem_ai_long_candidates.append(g)
            used_train_hashes.add(h)
    # Also harvest non-overlapping short sentences from disjoint AI long groups (preferring groups not kept in rem_ai_long
    # OR one short crop per group when needed — safe inside train_aug only!)
    short_crop_pool: List[Tuple[Dict[str, Any], str]] = []
    for g in ai_long_orig:
        if g["parent_id"] in val_parent_ids or not g["short_variants"]:
            continue
        if allowed_ai_set is not None and str(g.get("orig_domain", g.get("source", ""))).strip() not in allowed_ai_set:
            continue
        for s in g["short_variants"][:2]:
            sh = compute_normalized_sha256(s)
            if sh not in used_train_hashes:
                short_crop_pool.append((g, s))
                used_train_hashes.add(sh)
    rng.shuffle(short_crop_pool)
    rem_ai_short_all = rem_ai_short_candidates + short_crop_pool

    # Target final length-balanced bucket counts inside `train_sub_aug["official_legal"]`
    # Equalize short & long between human & AI so label correlation with length ~ 0.0!
    max_pairs = max(0, int(max_train_aug_pairs))
    target_per_class_extra = min(max_pairs, len(rem_hum_short) + len(rem_hum_long), len(rem_ai_short_all) + len(rem_ai_long_candidates))

    # Desired final totals per bucket: target_long = base_a_long + extra_a_long == base_h_long + extra_h_long
    # target_short = base_h_short + extra_h_short == base_a_short + extra_a_short
    best_plan = (0, 0, 0, 0)
    best_score = (-10**9, -1, -1)
    for add_hl in range(min(len(rem_hum_long), max_pairs) + 1):
        tot_hl = base_h_long + add_hl
        add_al = max(0, tot_hl - base_a_long)
        if add_al > len(rem_ai_long_candidates):
            continue
        max_add_s_h = min(len(rem_hum_short), max_pairs - add_hl)
        for add_hs in range(max_add_s_h + 1):
            add_as = add_hl + add_hs - add_al
            if add_as < 0 or add_as > len(rem_ai_short_all):
                continue
            tot_pair = add_hl + add_hs
            if tot_pair > target_per_class_extra:
                continue
            short_gap = abs((base_h_short + add_hs) - (base_a_short + add_as))
            long_gap = abs((base_h_long + add_hl) - (base_a_long + add_al))
            score = (-(short_gap + long_gap), tot_pair, min(add_hs, add_hl, add_as, add_al))
            if score > best_score:
                best_score = score
                best_plan = (add_hs, add_hl, add_as, add_al)

    if best_score[1] <= 0 and target_per_class_extra > 0:
        half = min(target_per_class_extra // 2, len(rem_hum_short), len(rem_hum_long), len(rem_ai_short_all), len(rem_ai_long_candidates))
        best_plan = (half, half, half, half)

    add_hs, add_hl, add_as, add_al = best_plan
    train_aug: List[Dict[str, Any]] = []
    for idx, g in enumerate(rem_hum_short[:add_hs]):
        train_aug.append(_make_record(g, None, f"aug_v7_legal_hs_{idx:04d}"))
    for idx, g in enumerate(rem_hum_long[:add_hl]):
        train_aug.append(_make_record(g, None, f"aug_v7_legal_hl_{idx:04d}"))
    for idx, (g, txt_ov) in enumerate(rem_ai_short_all[:add_as]):
        train_aug.append(_make_record(g, txt_ov, f"aug_v7_legal_as_{idx:04d}"))
    for idx, g in enumerate(rem_ai_long_candidates[:add_al]):
        train_aug.append(_make_record(g, None, f"aug_v7_legal_al_{idx:04d}"))

    rng.shuffle(train_aug)
    rng.shuffle(val_formal_hard)

    # Verify strict zero parent_id overlap & zero shingle/hash leakage
    train_parents = {r["parent_id"] for r in train_aug}
    val_parents = {r["parent_id"] for r in val_formal_hard}
    parent_overlap = len(train_parents.intersection(val_parents))

    combined_legal = [
        r for r in (list(train_sub_records or []) + train_aug)
        if str(r.get("domain", "")).strip() == "official_legal"
    ]
    h_lens = sorted(len(str(r["text"]).split()) for r in combined_legal if int(r["label"]) == 0)
    a_lens = sorted(len(str(r["text"]).split()) for r in combined_legal if int(r["label"]) == 1)
    vh_lens = sorted(len(str(r["text"]).split()) for r in val_formal_hard if int(r["label"]) == 0)
    va_lens = sorted(len(str(r["text"]).split()) for r in val_formal_hard if int(r["label"]) == 1)

    return {
        "train_aug": train_aug,
        "val_formal_hard": val_formal_hard,
        "stats": {
            "raw_unused_human_short": len(hum_short),
            "raw_unused_human_long": len(hum_long),
            "raw_unused_ai_short_native": len(ai_short_orig),
            "raw_unused_ai_long_native": len(ai_long_orig),
            "raw_unused_ai_short_all_rem": len(rem_ai_short_all),
            "added_train_aug": {
                "human_short": add_hs,
                "human_long": add_hl,
                "ai_short": add_as,
                "ai_long": add_al,
                "total": len(train_aug),
            },
            "val_formal_hard_count": len(val_formal_hard),
            "train_val_parent_overlap": parent_overlap,
            "combined_train_official_legal_med_words": {
                "human_n": len(h_lens),
                "human_med": h_lens[len(h_lens) // 2] if h_lens else 0,
                "ai_n": len(a_lens),
                "ai_med": a_lens[len(a_lens) // 2] if a_lens else 0,
            },
            "val_formal_hard_med_words": {
                "human_n": len(vh_lens),
                "human_med": vh_lens[len(vh_lens) // 2] if vh_lens else 0,
                "ai_n": len(va_lens),
                "ai_med": va_lens[len(va_lens) // 2] if va_lens else 0,
            },
        },
    }
