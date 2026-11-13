# -*- coding: utf-8 -*-
"""
scripts/expand_social_batches.py: Leakage-free social corpus expansion builder.
Combines verified Threads staging batches, optional live public Threads search,
2GIS Kazakh reviews, and Kazakh-filtered Mangi-NLP items while enforcing strict
SHA-256 and whitespace/case-normalized exclusion against KazAI-Bench v2 splits.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import glob
import hashlib
import json
import os
import re
import sys
import tempfile
from collections import Counter
from typing import Any, Dict, List, Set, Tuple

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from scripts.build_social_media_benchmark import anonymize_social_text
from src.scrapers.language_filter import detect_comment_language
from src.scrapers.threads_harvester import (
    harvest_threads_bulk,
    harvest_threads_search,
    search_threads_posts,
)

EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u26ff\u2700-\u27bf\ufe0f]")
DEFAULT_LIVE_QUERIES: List[str] = ["каспи", "кринж", "вайб", "бронь", "жеткізу"]


def _normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace for canonical overlap detection."""
    return " ".join((text or "").lower().split())


def _sha256_text(text: str) -> str:
    """Compute UTF-8 SHA-256 hex digest."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _strip_emojis(text: str) -> str:
    """Remove decorative emojis and collapse redundant whitespace."""
    cleaned = EMOJI_RE.sub("", text or "")
    return " ".join(cleaned.split())


def _load_forbidden_sets(
    test_csv: str,
    cross_domain_json: str,
) -> Tuple[Set[str], Set[str]]:
    """Build exact SHA-256 and normalized-text exclusion sets from held-out benchmarks."""
    forbidden_sha: Set[str] = set()
    forbidden_norm: Set[str] = set()

    def _register_forbidden(text_val: str, sha_val: str = "") -> None:
        if sha_val:
            forbidden_sha.add(sha_val)
        raw = (text_val or "").strip()
        if raw:
            forbidden_sha.add(_sha256_text(raw))
            forbidden_norm.add(_normalize_text(raw))
            stripped = _strip_emojis(raw)
            if stripped:
                forbidden_sha.add(_sha256_text(stripped))
                forbidden_norm.add(_normalize_text(stripped))

    if test_csv and os.path.isfile(test_csv):
        with open(test_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                _register_forbidden(
                    str(row.get("text") or ""),
                    str(row.get("sha256") or "").strip(),
                )

    if cross_domain_json and os.path.isfile(cross_domain_json):
        with open(cross_domain_json, "r", encoding="utf-8") as f:
            records = json.load(f)
        if isinstance(records, list):
            for rec in records:
                if isinstance(rec, dict):
                    _register_forbidden(
                        str(rec.get("text") or ""),
                        str(rec.get("sha256") or "").strip(),
                    )

    return forbidden_sha, forbidden_norm


def _extract_mangi_texts(record: Dict[str, Any]) -> List[str]:
    """Extract primary Kazakh text field(s) from a mangi_nlp.jsonl record."""
    task_type = str(record.get("task_type") or "")
    texts: List[str] = []
    if task_type == "translation":
        if record.get("target_language") == "kz" and record.get("target_text"):
            texts.append(str(record["target_text"]))
        if record.get("source_language") == "kz" and record.get("source_text"):
            texts.append(str(record["source_text"]))
    elif task_type == "sentiment_analysis":
        if record.get("text"):
            texts.append(str(record["text"]))
    elif task_type == "reading_comprehension":
        if record.get("passage"):
            texts.append(str(record["passage"]))
    elif task_type == "question_answering":
        if record.get("answer"):
            texts.append(str(record["answer"]))
    elif task_type == "instruction_following":
        if record.get("output"):
            texts.append(str(record["output"]))
    elif task_type == "grammar_exercise":
        if record.get("exercise"):
            texts.append(str(record["exercise"]))
    else:
        fallback = record.get("text") or record.get("output") or ""
        if fallback:
            texts.append(str(fallback))
    return texts


def _poll_live_threads(
    queries: List[str],
    timeout_sec: float = 5.0,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Politely poll public Threads search queries with graceful fallback if blocked."""
    collected: List[Dict[str, Any]] = []
    errors: List[str] = []
    try:
        with tempfile.TemporaryDirectory() as tmp_live_dir:
            for q in queries:
                try:
                    urls = search_threads_posts(query=q, limit=10, timeout_sec=timeout_sec)
                    if not urls:
                        continue
                    res = harvest_threads_bulk(
                        urls=urls,
                        output_dir=tmp_live_dir,
                        filter_non_kazakh=True,
                        delay_sec=0.2,
                        timeout_sec=timeout_sec,
                    )
                    if res.success and res.batch_file_path and os.path.isfile(res.batch_file_path):
                        with open(res.batch_file_path, "r", encoding="utf-8") as f:
                            payload = json.load(f)
                        for idx, it in enumerate(payload.get("items", [])):
                            if it.get("discarded"):
                                continue
                            txt = str(it.get("text_anonymized") or it.get("text") or "").strip()
                            if txt:
                                collected.append(
                                    {
                                        "comment_id": str(it.get("comment_id") or f"live_{q}_{idx}"),
                                        "post_id": str(it.get("post_id") or f"live_post_{q}_{idx}"),
                                        "text": txt,
                                    }
                                )
                except Exception as exc:
                    errors.append(str(exc))
    except Exception as exc:
        return f"error: {exc}", []

    if collected:
        return "fetched", collected
    if errors:
        return f"unavailable_with_errors ({len(errors)})", []
    return "unavailable_or_empty", []


def build_disjoint_social_batches(
    staged_dir: str = "data/threads_staged",
    reviews_csv: str = "data/raw_corpora_cache/reviews_2gis.csv",
    mangi_jsonl: str = "data/raw_corpora_cache/mangi_nlp.jsonl",
    test_csv: str = "data/kazai_bench_v2_test.csv",
    cross_domain_json: str = "data/kazai_bench_v2_cross_domain.json",
    output_dir: str = "data/social_staged_v2",
    fetch_live_threads: bool = False,
    chunk_size: int = 50,
) -> Dict[str, Any]:
    """
    Build leakage-free staged social batches under `output_dir`.
    Every emitted item passes both exact SHA-256 and whitespace/case-normalized exclusion
    against `test_csv` and `cross_domain_json`.
    """
    forbidden_sha, forbidden_norm = _load_forbidden_sets(test_csv, cross_domain_json)
    seen_norms: Set[str] = set()
    accepted_items: List[Dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    excluded_leakage_matches = 0
    excluded_duplicates = 0

    def _try_accept(
        raw_text: str,
        comment_id: str,
        post_id: str,
        source: str,
        require_kk_filter: bool,
        min_len: int,
    ) -> None:
        nonlocal excluded_leakage_matches, excluded_duplicates
        raw = (raw_text or "").strip()
        if not raw:
            return
        anon = anonymize_social_text(raw)
        if not anon:
            return

        # Check leakage before emoji removal
        for probe in (raw, anon):
            if _sha256_text(probe) in forbidden_sha or _normalize_text(probe) in forbidden_norm:
                excluded_leakage_matches += 1
                return

        clean = _strip_emojis(anon)
        if len(clean) < min_len:
            return

        # Check leakage after emoji removal
        clean_sha = _sha256_text(clean)
        clean_norm = _normalize_text(clean)
        if clean_sha in forbidden_sha or clean_norm in forbidden_norm:
            excluded_leakage_matches += 1
            return

        lang, _, _ = detect_comment_language(clean)
        if require_kk_filter and lang != "kk":
            return

        if clean_norm in seen_norms:
            excluded_duplicates += 1
            return
        seen_norms.add(clean_norm)

        accepted_items.append(
            {
                "comment_id": comment_id,
                "post_id": post_id,
                "text_anonymized": clean,
                "lang": lang,
                "verified": True,
                "discarded": False,
                "source": source,
                "sha256": clean_sha,
            }
        )
        source_counts[source] += 1

    # 1. Verified staged Threads batches
    if staged_dir and os.path.isdir(staged_dir):
        for path in sorted(glob.glob(os.path.join(staged_dir, "batch_*.json"))):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    batch_data = json.load(f)
            except Exception:
                continue
            if not isinstance(batch_data, dict) or not batch_data.get("verified", False):
                continue
            for idx, item in enumerate(batch_data.get("items", [])):
                if not isinstance(item, dict):
                    continue
                if not item.get("verified") or item.get("discarded"):
                    continue
                txt = str(item.get("text_anonymized") or item.get("text") or "").strip()
                cid = str(item.get("comment_id") or f"staged_{idx}")
                pid = str(item.get("post_id") or f"staged_post_{idx}")
                _try_accept(
                    txt,
                    comment_id=cid,
                    post_id=pid,
                    source="threads_staged",
                    require_kk_filter=False,
                    min_len=4,
                )

    # 2. Optional live public Threads search
    live_threads_status = "skipped"
    live_threads_count = 0
    if fetch_live_threads:
        live_threads_status, live_items = _poll_live_threads(DEFAULT_LIVE_QUERIES, timeout_sec=5.0)
        before_live = source_counts["threads_live"]
        for item in live_items:
            _try_accept(
                item["text"],
                comment_id=item["comment_id"],
                post_id=item["post_id"],
                source="threads_live",
                require_kk_filter=True,
                min_len=12,
            )
        live_threads_count = source_counts["threads_live"] - before_live

    # 3. 2GIS Kazakh reviews (label strictly ignored)
    if reviews_csv and os.path.isfile(reviews_csv):
        with open(reviews_csv, "r", encoding="utf-8") as f:
            for idx, row in enumerate(csv.DictReader(f)):
                txt = str(row.get("text") or "")
                _try_accept(
                    txt,
                    comment_id=f"rev2gis_c_{idx}",
                    post_id=f"rev2gis_{idx}",
                    source="reviews_2gis",
                    require_kk_filter=True,
                    min_len=12,
                )

    # 4. Mangi-NLP Kazakh items
    if mangi_jsonl and os.path.isfile(mangi_jsonl):
        with open(mangi_jsonl, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line_s = line.strip()
                if not line_s:
                    continue
                try:
                    rec = json.loads(line_s)
                except Exception:
                    continue
                if not isinstance(rec, dict):
                    continue
                rec_id = str(rec.get("id") or idx)
                for sub_idx, cand_text in enumerate(_extract_mangi_texts(rec)):
                    _try_accept(
                        cand_text,
                        comment_id=f"mangi_c_{idx}_{sub_idx}",
                        post_id=f"mangi_{rec_id}",
                        source="mangi_nlp",
                        require_kk_filter=True,
                        min_len=12,
                    )

    os.makedirs(output_dir, exist_ok=True)
    for stale_path in glob.glob(os.path.join(output_dir, "batch_*.json")):
        try:
            os.remove(stale_path)
        except OSError:
            pass

    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    batch_filenames: List[str] = []
    effective_chunk = max(1, int(chunk_size))
    for start in range(0, len(accepted_items), effective_chunk):
        chunk_idx = (start // effective_chunk) + 1
        batch_id = f"batch_{chunk_idx:03d}"
        filename = f"{batch_id}.json"
        batch_payload = {
            "schema_version": "1.0",
            "batch_id": batch_id,
            "source_query": "disjoint_social_v2",
            "generated_at": now_iso,
            "verified": True,
            "items": accepted_items[start : start + effective_chunk],
        }
        with open(os.path.join(output_dir, filename), "w", encoding="utf-8") as f:
            json.dump(batch_payload, f, ensure_ascii=False, indent=2)
        batch_filenames.append(filename)

    summary: Dict[str, Any] = {
        "version": "1.0.0",
        "generated_at": now_iso,
        "output_dir": output_dir,
        "batch_files": batch_filenames,
        "total_verified_comments": len(accepted_items),
        "excluded_leakage_matches": excluded_leakage_matches,
        "excluded_duplicates": excluded_duplicates,
        "source_breakdown": dict(source_counts),
        "live_threads_status": live_threads_status,
        "live_threads_count": live_threads_count,
    }
    with open(os.path.join(output_dir, "batch_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build leakage-free v2 social batches disjoint from KazAI-Bench v2 splits."
    )
    parser.add_argument("--staged-dir", default="data/threads_staged")
    parser.add_argument("--reviews-csv", default="data/raw_corpora_cache/reviews_2gis.csv")
    parser.add_argument("--mangi-jsonl", default="data/raw_corpora_cache/mangi_nlp.jsonl")
    parser.add_argument("--test-csv", default="data/kazai_bench_v2_test.csv")
    parser.add_argument("--cross-domain-json", default="data/kazai_bench_v2_cross_domain.json")
    parser.add_argument("--output-dir", default="data/social_staged_v2")
    parser.add_argument(
        "--fetch-live",
        "--fetch-live-threads",
        dest="fetch_live",
        action="store_true",
        help="Optionally poll public Threads search queries before building batches.",
    )
    parser.add_argument("--chunk-size", type=int, default=50)
    args = parser.parse_args()

    summary = build_disjoint_social_batches(
        staged_dir=args.staged_dir,
        reviews_csv=args.reviews_csv,
        mangi_jsonl=args.mangi_jsonl,
        test_csv=args.test_csv,
        cross_domain_json=args.cross_domain_json,
        output_dir=args.output_dir,
        fetch_live_threads=args.fetch_live,
        chunk_size=args.chunk_size,
    )
    print(
        f"Built {len(summary['batch_files'])} disjoint batches in {summary['output_dir']}: "
        f"total={summary['total_verified_comments']}, "
        f"leakage_excluded={summary['excluded_leakage_matches']}, "
        f"duplicates_excluded={summary['excluded_duplicates']}, "
        f"live_status={summary['live_threads_status']}"
    )


if __name__ == "__main__":
    main()
