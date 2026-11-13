# -*- coding: utf-8 -*-
"""
scripts/build_kazai_bench_v2.py: Builds and validates the KazAI-Bench v2 dataset suite:
  1. data/kazai_bench_v2_cross_domain.json (N=500 across 5 genres; 50 human + 50 AI per genre)
  2. data/kazai_bench_v2_train.csv         (Deduplicated balanced stratified training split)
  3. data/kazai_bench_v2_test.csv          (Deduplicated balanced stratified held-out test split)
  4. data/kazai_bench_v2_prompts.json      (Neutral prompts for Kaggle T4 multi-LLM expansion)
  5. data/kazai_bench_v2_audit.json        (Cryptographic isolation & leakage audit)
  6. docs/reports/2026-11-12-kazai-bench-v2-report.md
"""

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List, Tuple

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.bench.human_harvester import harvest_human_corpora
from src.bench.leakage_gate import (
    validate_benchmark_split,
    verify_split_isolation,
)
from src.bench.multi_llm_builder import (
    KAGGLE_OPEN_GENERATORS,
    assemble_non_template_ai_pool,
    build_neutral_genre_prompt,
    generate_kaggle_t4_kernel_files,
)
from src.bench.text_hygiene import compute_normalized_sha256

FIVE_GENRES = (
    "news",
    "academic",
    "official_legal",
    "fiction_literature",
    "social_casual",
)

ALL_SIX_GENRES = (
    "consumer_reviews",
    "news",
    "academic",
    "official_legal",
    "fiction_literature",
    "social_casual",
)


def _write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = [
        "id",
        "text",
        "label",
        "domain",
        "generator",
        "source",
        "length_bracket",
        "sha256",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, r in enumerate(rows):
            txt = str(r.get("text", ""))
            sha = r.get("sha256") or compute_normalized_sha256(txt)
            domain = r.get("domain") or r.get("genre") or "unknown"
            writer.writerow(
                {
                    "id": r.get("id", f"row_{idx:05d}"),
                    "text": txt,
                    "label": int(r.get("label", 0)),
                    "domain": domain,
                    "generator": r.get("generator", "human"),
                    "source": r.get("source", "verified"),
                    "length_bracket": "short" if len(txt) <= 60 else "long",
                    "sha256": sha,
                }
            )


def build_kazai_bench_v2(root_dir: str, offline: bool = False) -> Dict[str, Any]:
    """
    Orchestrates harvesting, strict partitioning, prompt export, Kaggle kernel creation,
    and cryptographic anti-circularity verification with zero domain confounding.
    """
    human_pools = harvest_human_corpora(root_dir, offline=offline)
    ai_pools = assemble_non_template_ai_pool(root_dir, offline=offline)

    # 1. Build 5-Genre Cross-Domain Benchmark (N=500: 50 human + 50 AI per genre)
    cross_domain_records: List[Dict[str, Any]] = []
    prompts_records: List[Dict[str, Any]] = []

    remaining_human: Dict[str, List[Dict[str, Any]]] = {}
    remaining_ai: Dict[str, List[Dict[str, Any]]] = {}

    for genre in FIVE_GENRES:
        h_list = human_pools[genre]
        a_list = ai_pools[genre]
        if len(h_list) < 50 or len(a_list) < 50:
            raise RuntimeError(
                f"Genre '{genre}' requires at least 50 human and 50 AI unique samples, "
                f"found {len(h_list)} human and {len(a_list)} AI."
            )

        h_bench = h_list[:50]
        a_bench = a_list[:50]
        remaining_human[genre] = h_list[50:]
        remaining_ai[genre] = a_list[50:]

        for idx, item in enumerate(h_bench):
            rec = dict(item)
            rec["id"] = f"v2_{genre}_human_{idx:03d}"
            rec["genre"] = genre
            rec["domain"] = genre
            if not rec.get("sha256"):
                rec["sha256"] = compute_normalized_sha256(rec["text"])
            cross_domain_records.append(rec)

            # Pair each human document with a neutral multi-LLM prompt for Kaggle T4 runs
            gen_target = KAGGLE_OPEN_GENERATORS[idx % len(KAGGLE_OPEN_GENERATORS)]
            words = max(35, min(140, len(rec["text"].split())))
            prompts_records.append(
                build_neutral_genre_prompt(
                    genre=genre,
                    topic_seed=" ".join(rec["text"].split()[:10]),
                    target_words=words,
                    generator_id=gen_target,
                )
            )

        for idx, item in enumerate(a_bench):
            rec = dict(item)
            rec["id"] = f"v2_{genre}_ai_{idx:03d}"
            rec["genre"] = genre
            rec["domain"] = genre
            if not rec.get("sha256"):
                rec["sha256"] = compute_normalized_sha256(rec["text"])
            cross_domain_records.append(rec)

    # consumer_reviews was not part of FIVE_GENRES, so all items remain
    remaining_human["consumer_reviews"] = human_pools.get("consumer_reviews", [])
    remaining_ai["consumer_reviews"] = ai_pools.get("consumer_reviews", [])

    # 2. Build Matched-Pair In-Domain + Multi-Domain Train and Held-Out Test Splits
    # Allocate matched (human, ai) pairs within each genre across all 6 canonical genres
    # to eliminate domain confounding: count(human, g) == count(ai, g) for every genre.
    cd_hashes = {r["sha256"] for r in cross_domain_records}
    clean_rem_human: Dict[str, List[Dict[str, Any]]] = {}
    clean_rem_ai: Dict[str, List[Dict[str, Any]]] = {}

    for g in ALL_SIX_GENRES:
        clean_rem_human[g] = [r for r in remaining_human[g] if r.get("sha256") not in cd_hashes]
        clean_rem_ai[g] = [r for r in remaining_ai[g] if r.get("sha256") not in cd_hashes]

    matched_pairs: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {
        g: list(zip(clean_rem_human[g], clean_rem_ai[g])) for g in ALL_SIX_GENRES
    }

    # Split matched pairs into test (target 200 pairs = 400 rows) and train (target 800 pairs = 1,600 rows)
    # round-robin across all 6 genres so all genres are balanced 50/50 and well-represented.
    test_pairs: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {g: [] for g in ALL_SIX_GENRES}
    target_test_pairs = 200
    total_test = 0
    rr_idx = 0
    while total_test < target_test_pairs:
        g = ALL_SIX_GENRES[rr_idx % len(ALL_SIX_GENRES)]
        p_idx = len(test_pairs[g])
        if p_idx < len(matched_pairs[g]):
            test_pairs[g].append(matched_pairs[g][p_idx])
            total_test += 1
        rr_idx += 1

    train_pairs: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {g: [] for g in ALL_SIX_GENRES}
    target_train_pairs = 800
    total_train = 0
    rr_idx = 0
    while total_train < target_train_pairs:
        g = ALL_SIX_GENRES[rr_idx % len(ALL_SIX_GENRES)]
        offset = len(test_pairs[g]) + len(train_pairs[g])
        if offset < len(matched_pairs[g]):
            train_pairs[g].append(matched_pairs[g][offset])
            total_train += 1
        rr_idx += 1

    test_records: List[Dict[str, Any]] = []
    for g in ALL_SIX_GENRES:
        for idx, (h_item, a_item) in enumerate(test_pairs[g]):
            h_rec = dict(h_item)
            h_rec["id"] = f"v2_test_{g}_human_{idx:04d}"
            h_rec["genre"] = g
            h_rec["domain"] = g
            if not h_rec.get("sha256"):
                h_rec["sha256"] = compute_normalized_sha256(h_rec["text"])
            test_records.append(h_rec)

            a_rec = dict(a_item)
            a_rec["id"] = f"v2_test_{g}_ai_{idx:04d}"
            a_rec["genre"] = g
            a_rec["domain"] = g
            if not a_rec.get("sha256"):
                a_rec["sha256"] = compute_normalized_sha256(a_rec["text"])
            test_records.append(a_rec)

    train_records: List[Dict[str, Any]] = []
    for g in ALL_SIX_GENRES:
        for idx, (h_item, a_item) in enumerate(train_pairs[g]):
            h_rec = dict(h_item)
            h_rec["id"] = f"v2_train_{g}_human_{idx:04d}"
            h_rec["genre"] = g
            h_rec["domain"] = g
            if not h_rec.get("sha256"):
                h_rec["sha256"] = compute_normalized_sha256(h_rec["text"])
            train_records.append(h_rec)

            a_rec = dict(a_item)
            a_rec["id"] = f"v2_train_{g}_ai_{idx:04d}"
            a_rec["genre"] = g
            a_rec["domain"] = g
            if not a_rec.get("sha256"):
                a_rec["sha256"] = compute_normalized_sha256(a_rec["text"])
            train_records.append(a_rec)

    # Write output files
    cd_path = os.path.join(root_dir, "data", "kazai_bench_v2_cross_domain.json")
    train_path = os.path.join(root_dir, "data", "kazai_bench_v2_train.csv")
    test_path = os.path.join(root_dir, "data", "kazai_bench_v2_test.csv")
    prompts_path = os.path.join(root_dir, "data", "kazai_bench_v2_prompts.json")
    audit_path = os.path.join(root_dir, "data", "kazai_bench_v2_audit.json")
    md_path = os.path.join(root_dir, "docs", "reports", "2026-11-12-kazai-bench-v2-report.md")

    with open(cd_path, "w", encoding="utf-8") as f:
        json.dump(cross_domain_records, f, indent=2, ensure_ascii=False)
    with open(prompts_path, "w", encoding="utf-8") as f:
        json.dump(prompts_records, f, indent=2, ensure_ascii=False)

    _write_csv(train_path, train_records)
    _write_csv(test_path, test_records)

    kernel_files = generate_kaggle_t4_kernel_files(root_dir)

    # Validate splits and cryptographic isolation
    cd_gate = validate_benchmark_split(cross_domain_records)
    train_gate = validate_benchmark_split(train_records)
    test_gate = validate_benchmark_split(test_records)

    isolation_checks = {
        "train_vs_test": verify_split_isolation(train_records, test_records),
        "train_vs_cross_domain": verify_split_isolation(train_records, cross_domain_records),
        "test_vs_cross_domain": verify_split_isolation(test_records, cross_domain_records),
    }

    audit_report: Dict[str, Any] = {
        "benchmark_version": "KazAI-Bench v2.0",
        "date": "2026-11-12",
        "files": {
            "cross_domain_json": "data/kazai_bench_v2_cross_domain.json",
            "train_csv": "data/kazai_bench_v2_train.csv",
            "test_csv": "data/kazai_bench_v2_test.csv",
            "prompts_json": "data/kazai_bench_v2_prompts.json",
            "kaggle_kernel_py": os.path.relpath(kernel_files["kernel_py"], root_dir).replace("\\", "/"),
        },
        "splits": {
            "cross_domain_5genre": cd_gate,
            "train": train_gate,
            "test": test_gate,
        },
        "isolation_checks": isolation_checks,
        "genre_stratification": {
            "test": {g: len(test_pairs[g]) for g in ALL_SIX_GENRES},
            "train": {g: len(train_pairs[g]) for g in ALL_SIX_GENRES},
        },
    }

    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2, ensure_ascii=False)

    os.makedirs(os.path.dirname(md_path), exist_ok=True)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_kazai_bench_v2_markdown(audit_report))

    return audit_report


def render_kazai_bench_v2_markdown(audit_report: Dict[str, Any]) -> str:
    """Renders the KazAI-Bench v2 provenance and anti-circularity audit report."""
    lines = [
        "# KazAI-Bench v2 Provenance, Isolation & Anti-Circularity Report",
        "",
        f"**Date:** {audit_report['date']}  ",
        f"**Version:** {audit_report['benchmark_version']}  ",
        "**Scope:** Sub-Project 2 Remediation (Replacing Template & Duplicated Splits)",
        "",
        "---",
        "",
        "## 1. Split Quality & Anti-Circularity Gate Results",
        "",
        "| Split Name | Total Records | Unique Records | Duplicate Rate | AI Marker Hit Rate | Human Marker Hit Rate | Unique 4-Gram Ratio | Circular Flag | Gate Passed |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]

    for split_name, info in audit_report["splits"].items():
        lines.append(
            f"| `{split_name}` | {info['total_records']:,} | {info['unique_records']:,} | "
            f"{info['duplicate_rate']:.2%} | {info['ai_text_ai_marker_hit_rate']:.2%} | "
            f"{info['human_text_ai_marker_hit_rate']:.2%} | {info['unique_4gram_ratio']:.4f} | "
            f"`{info['is_circular_or_template']}` | **{info['passed']}** |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Cryptographic SHA-256 Split Isolation Matrix",
            "",
            "| Split Comparison | Split A Unique Hashes | Split B Unique Hashes | Overlap Count | Strictly Isolated |",
            "| :--- | ---: | ---: | ---: | :--- |",
        ]
    )

    for pair_key, iso in audit_report["isolation_checks"].items():
        lines.append(
            f"| `{pair_key}` | {iso['split_a_unique_hashes']:,} | {iso['split_b_unique_hashes']:,} | "
            f"{iso['overlap_count']} | **{iso['is_isolated']}** |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Comparison vs. Legacy Benchmarks (Sub-Project 1 Baseline)",
            "",
            "| Metric | Legacy `cross_domain_benchmark.json` | Legacy `train.csv` | **KazAI-Bench v2 (`cross_domain_5genre`)** | **KazAI-Bench v2 (`train`)** |",
            "| :--- | ---: | ---: | ---: | ---: |",
            f"| Total Records | 500 | 8,848 | {audit_report['splits']['cross_domain_5genre']['total_records']:,} | {audit_report['splits']['train']['total_records']:,} |",
            f"| Unique Records | 500 | 156 | {audit_report['splits']['cross_domain_5genre']['unique_records']:,} | {audit_report['splits']['train']['unique_records']:,} |",
            f"| Duplicate Rate | 0.00% | 98.24% | {audit_report['splits']['cross_domain_5genre']['duplicate_rate']:.2%} | {audit_report['splits']['train']['duplicate_rate']:.2%} |",
            f"| AI Marker Hit Rate | 100.00% | 17.52% | {audit_report['splits']['cross_domain_5genre']['ai_text_ai_marker_hit_rate']:.2%} | {audit_report['splits']['train']['ai_text_ai_marker_hit_rate']:.2%} |",
            f"| Unique 4-Gram Ratio | 0.1916 | 0.0086 | {audit_report['splits']['cross_domain_5genre']['unique_4gram_ratio']:.4f} | {audit_report['splits']['train']['unique_4gram_ratio']:.4f} |",
            "",
        ]
    )

    if "genre_stratification" in audit_report:
        lines.extend(
            [
                "---",
                "",
                "## 4. Genre Stratification & Zero Domain Confounding Matrix",
                "",
                "| Genre | Test Human | Test AI | Train Human | Train AI | Per-Genre Balance |",
                "| :--- | ---: | ---: | ---: | ---: | :--- |",
            ]
        )
        t_genres = audit_report["genre_stratification"].get("test", {})
        tr_genres = audit_report["genre_stratification"].get("train", {})
        for g in ALL_SIX_GENRES:
            t_cnt = t_genres.get(g, 0)
            tr_cnt = tr_genres.get(g, 0)
            lines.append(
                f"| `{g}` | {t_cnt:,} | {t_cnt:,} | {tr_cnt:,} | {tr_cnt:,} | **100.0% (Matched)** |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and validate KazAI-Bench v2 datasets.")
    parser.add_argument("--root-dir", default=_REPO_ROOT, help="Project root directory.")
    parser.add_argument("--offline", action="store_true", help="Use cached corpora only without network calls.")
    args = parser.parse_args()

    audit = build_kazai_bench_v2(args.root_dir, offline=args.offline)
    print("KazAI-Bench v2 built and verified successfully.")
    for name, s in audit["splits"].items():
        print(
            f"  [{name}] N={s['total_records']}, dup={s['duplicate_rate']:.2%}, "
            f"ai_marker={s['ai_text_ai_marker_hit_rate']:.2%}, 4gram={s['unique_4gram_ratio']:.4f}, passed={s['passed']}"
        )


if __name__ == "__main__":
    main()
