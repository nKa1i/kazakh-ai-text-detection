# -*- coding: utf-8 -*-
"""Tests for Sub-Project 4 Track 1: Sentinel hardening, native root guard, stem audit, and disjoint social batches."""

import csv
import glob
import hashlib
import json
import os
import re
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.fst_sentinel import AutoFSTSentinel, passes_morphophonological_promotion
from src.auto_fst.guard import RESERVED_NATIVE_ROOTS, RegressionGuard
from src.auto_fst.stem_audit import build_native_speaker_stem_audit
from scripts.expand_social_batches import build_disjoint_social_batches

EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u26ff\u2700-\u27bf\ufe0f]")


def test_single_post_voiceless_fast_track_rejected_and_two_post_accepted():
    single_post_entry = {
        "posts": {"p1"},
        "affixes": {"тан"},
        "count": 1,
        "harmony": "hard",
        "coda": "voiceless",
    }
    ok_single, rule_single = passes_morphophonological_promotion("официант", single_post_entry)
    assert ok_single is False
    assert rule_single == ""

    single_post_high_count = {
        "posts": {"p1"},
        "affixes": {"тан"},
        "count": 3,
        "harmony": "hard",
        "coda": "voiceless",
    }
    ok_single_high, rule_single_high = passes_morphophonological_promotion(
        "официант", single_post_high_count
    )
    assert ok_single_high is False
    assert rule_single_high == ""

    two_post_low_count = {
        "posts": {"p1", "p2"},
        "affixes": {"тан"},
        "count": 1,
        "harmony": "hard",
        "coda": "voiceless",
    }
    ok_low_count, rule_low_count = passes_morphophonological_promotion(
        "официант", two_post_low_count
    )
    assert ok_low_count is False
    assert rule_low_count == ""

    two_post_entry = {
        "posts": {"p1", "p2"},
        "affixes": {"тан"},
        "count": 2,
        "harmony": "hard",
        "coda": "voiceless",
    }
    ok_two, rule_two = passes_morphophonological_promotion("официант", two_post_entry)
    assert ok_two is True
    assert rule_two == "voiceless_coda_assimilation"


def test_regression_guard_blocks_all_8_mispromoted_native_stems():
    guard = RegressionGuard()
    mispromoted_native = [
        "қайнат",
        "жиіркеніш",
        "мазақ",
        "қонақ",
        "ниет",
        "сөйле",
        "сөйлеу",
        "қалдыр",
    ]
    for stem in mispromoted_native:
        ok, reason = guard.validate_candidate(stem)
        assert ok is False, f"Native stem '{stem}' must be blocked by RegressionGuard"
        assert "native" in reason.lower() or "inflected" in reason.lower()

    assert guard.is_inflected_native_variant("сөйлеу") is True
    assert guard.is_inflected_native_variant("официант") is False

    for loanword in ("официант", "кринж"):
        assert loanword not in RESERVED_NATIVE_ROOTS
        ok_loan, _ = guard.validate_candidate(loanword)
        assert ok_loan is True, f"Genuine loanword '{loanword}' must pass RegressionGuard"


def test_build_native_speaker_stem_audit_exports_10_stems_and_contexts(tmp_path):
    out_json = tmp_path / "audit.json"
    out_md = tmp_path / "audit.md"
    audit = build_native_speaker_stem_audit(
        lexicon_path=os.path.join(PROJECT_ROOT, "data", "discovered_lexicon.json"),
        staged_dir=os.path.join(PROJECT_ROOT, "data", "threads_staged"),
        output_json_path=str(out_json),
        output_md_path=str(out_md),
    )
    assert audit["total_stems"] == 10
    assert audit["single_post_fast_track_count"] == 7
    assert out_json.is_file()
    assert out_md.is_file()

    for stem_entry in audit["stems"]:
        assert stem_entry["reviewer_verdict"] == "PENDING_NATIVE_REVIEW"

    json_text = out_json.read_text(encoding="utf-8")
    assert EMOJI_RE.search(json_text) is None

    md_text = out_md.read_text(encoding="utf-8")
    assert "официант" in md_text
    assert "қонақ" in md_text
    assert "PENDING_NATIVE_REVIEW" in md_text
    assert EMOJI_RE.search(md_text) is None


def test_build_disjoint_social_batches_has_zero_leakage(tmp_path):
    out_dir = tmp_path / "social_v2"
    summary = build_disjoint_social_batches(
        staged_dir=os.path.join(PROJECT_ROOT, "data", "threads_staged"),
        reviews_csv=os.path.join(PROJECT_ROOT, "data", "raw_corpora_cache", "reviews_2gis.csv"),
        mangi_jsonl=os.path.join(PROJECT_ROOT, "data", "raw_corpora_cache", "mangi_nlp.jsonl"),
        test_csv=os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_test.csv"),
        cross_domain_json=os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_cross_domain.json"),
        output_dir=str(out_dir),
        fetch_live_threads=False,
    )
    assert summary["total_verified_comments"] >= 200
    assert summary["excluded_leakage_matches"] >= 2

    with open(
        os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_cross_domain.json"),
        encoding="utf-8",
    ) as f:
        cd = json.load(f)
    with open(
        os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_test.csv"),
        encoding="utf-8",
    ) as f:
        ts = list(csv.DictReader(f))

    forbidden_sha = {r["sha256"] for r in cd} | {r["sha256"] for r in ts}
    forbidden_norm = {
        " ".join(r["text"].lower().split()) for r in cd
    } | {
        " ".join(r["text"].lower().split()) for r in ts
    }

    batch_files = sorted(glob.glob(os.path.join(str(out_dir), "batch_*.json")))
    batch_files = [p for p in batch_files if os.path.basename(p) != "batch_summary.json"]
    assert len(batch_files) >= 1

    total_items = 0
    for bf in batch_files:
        with open(bf, encoding="utf-8") as f:
            payload = json.load(f)
        assert payload.get("verified") is True
        for it in payload.get("items", []):
            total_items += 1
            txt = it["text_anonymized"].strip()
            assert it.get("verified") is True
            assert "label" not in it
            sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            norm = " ".join(txt.lower().split())
            assert sha not in forbidden_sha
            assert norm not in forbidden_norm
    assert total_items == summary["total_verified_comments"]
