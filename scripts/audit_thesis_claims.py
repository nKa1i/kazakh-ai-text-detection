# -*- coding: utf-8 -*-
"""
scripts/audit_thesis_claims.py: Runs the end-to-end Empirical Claims & Reproducibility
Audit across Chapters 3-6 of the dissertation and writes:
  - data/claims_audit_report.json
  - docs/reports/2026-11-12-claims-audit.md
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter
from typing import Any, Dict, List, Optional

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.audit.artifact_verifier import (
    audit_dataset_files,
    audit_lexicon_promotions,
    compute_marker_leakage,
    inspect_model_artifacts,
)
from src.audit.latex_claim_extractor import (
    audit_scalar_claims,
    classify_thesis_tables,
)


def _load_records_for_leakage(abs_path: str) -> List[Dict[str, Any]]:
    if not os.path.isfile(abs_path):
        return []
    if abs_path.endswith(".json"):
        with open(abs_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    if abs_path.endswith(".jsonl"):
        records: List[Dict[str, Any]] = []
        with open(abs_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return records
    if abs_path.endswith(".csv"):
        with open(abs_path, "r", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    return []


def run_full_claims_audit(
    root_dir: str,
    output_json_path: Optional[str] = None,
    output_md_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Executes all Sub-Project 1 audit checks and writes machine-readable JSON
    and human-readable Markdown reports.
    """
    model_artifacts = inspect_model_artifacts(root_dir)
    dataset_files = audit_dataset_files(root_dir)
    lexicon_audit = audit_lexicon_promotions(root_dir)
    scalar_claims = audit_scalar_claims(root_dir)
    table_verdicts = classify_thesis_tables(root_dir)

    leakage_targets = [
        "data/cross_domain_benchmark.json",
        "data/kazakh_aigc_paired_2k.json",
        "data/kaz_mage_eval_6k.json",
        "dataset_package/data/train.csv",
        "dataset_package/data/ood_test.csv",
    ]
    marker_leakage: Dict[str, Dict[str, Any]] = {}
    for rel_path in leakage_targets:
        records = _load_records_for_leakage(os.path.join(root_dir, rel_path))
        marker_leakage[rel_path] = compute_marker_leakage(records)

    verdict_counts = Counter(t["verdict"] for t in table_verdicts)

    report: Dict[str, Any] = {
        "audit_date": "2026-11-12",
        "subproject": "Sub-Project 1: Empirical Claims & Reproducibility Audit",
        "summary": {
            "total_tables_audited": len(table_verdicts),
            "verdict_counts": dict(verdict_counts),
            "total_scalar_claims_audited": len(scalar_claims),
            "onnx_fallback_active_by_default": model_artifacts["onnx_fallback_active_by_default"],
        },
        "model_artifacts": model_artifacts,
        "dataset_files": dataset_files,
        "marker_leakage": marker_leakage,
        "lexicon_audit": lexicon_audit,
        "table_verdicts": table_verdicts,
        "scalar_claims": scalar_claims,
    }

    if output_json_path:
        os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    if output_md_path:
        os.makedirs(os.path.dirname(output_md_path), exist_ok=True)
        md_content = render_markdown_audit_report(report)
        with open(output_md_path, "w", encoding="utf-8") as f:
            f.write(md_content)

    return report


def render_markdown_audit_report(report: Dict[str, Any]) -> str:
    """Renders the structured audit dictionary into a clean Markdown report."""
    lines: List[str] = [
        "# Dissertation Empirical Claims & Reproducibility Audit Report",
        "",
        f"**Date:** {report['audit_date']}  ",
        f"**Scope:** {report['subproject']}  ",
        "**Target Chapters:** Chapters 3, 4, 5, and 6 (`thesis/chapters/03_*.tex` - `06_*.tex`)",
        "",
        "---",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Total Empirical Tables Audited:** {report['summary']['total_tables_audited']}",
        f"- **Verdict Breakdown:** `{json.dumps(report['summary']['verdict_counts'])}`",
        f"- **Silent ONNX Heuristic Fallback Active:** `{report['summary']['onnx_fallback_active_by_default']}`",
        "",
        "---",
        "",
        "## 2. Model Weights & Inference Engine Audit",
        "",
        "### 2.1 ONNX Detector Weights",
        "",
        "| Relative Path | Exists | Size (Bytes) |",
        "| :--- | :--- | ---: |",
    ]

    for path, info in report["model_artifacts"]["onnx_weights"].items():
        lines.append(f"| `{path}` | `{info['exists']}` | {info['size_bytes']:,} |")

    lines.extend(
        [
            "",
            "### 2.2 PyTorch Checkpoints (Inspected via `zipfile`/`pickletools`)",
            "",
            "| Relative Path | Exists | Size (Bytes) | Has Dual-Stream Gate | Inferred Architecture |",
            "| :--- | :--- | ---: | :--- | :--- |",
        ]
    )

    for path, info in report["model_artifacts"]["pytorch_checkpoints"].items():
        lines.append(
            f"| `{path}` | `{info.get('exists')}` | {info.get('size_bytes', 0):,} | "
            f"`{info.get('has_dual_stream_gate', False)}` | `{info.get('inferred_architecture', 'N/A')}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Dataset Provenance & Sample Size Matrix",
            "",
            "| Dataset File | Exists | Row Count | Unique Texts | Duplicate Rate | Label Distribution |",
            "| :--- | :--- | ---: | ---: | ---: | :--- |",
        ]
    )

    for path, info in report["dataset_files"].items():
        lines.append(
            f"| `{path}` | `{info.get('exists')}` | {info.get('row_count', 0):,} | "
            f"{info.get('unique_text_count', 0):,} | {info.get('duplicate_rate', 0.0):.2%} | "
            f"`{json.dumps(info.get('label_distribution', {}), ensure_ascii=False)}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Heuristic Regex Marker Leakage & Template Repetition Audit",
            "",
            "| Dataset File | Total | AI Hit Rate (`AI_MARKERS`) | Human Hit Rate (`AI_MARKERS`) | Unique 4-Gram Ratio | Circular / Template Flag |",
            "| :--- | ---: | ---: | ---: | ---: | :--- |",
        ]
    )

    for path, leak in report["marker_leakage"].items():
        lines.append(
            f"| `{path}` | {leak['total_records']:,} | {leak['ai_text_ai_marker_hit_rate']:.2%} | "
            f"{leak['human_text_ai_marker_hit_rate']:.2%} | {leak['unique_4gram_ratio']:.4f} | "
            f"`{leak['is_circular_or_template']}` |"
        )

    lex = report["lexicon_audit"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Track 1 (`ThreadsSentinel`) Lexicon Promotion Audit",
            "",
            f"- **Total Promoted Roots (`data/discovered_lexicon.json`):** {lex['total_promoted_roots']} (`{', '.join(lex['promoted_roots'])}`)",
            f"- **Single-Post Fast-Track Promotions (`distinct_posts == 1`):** {len(lex['single_post_promotions'])} (`{', '.join(lex['single_post_promotions'])}`)",
            f"- **Multi-Post Promotions (`distinct_posts >= 2`):** {len(lex['multi_post_promotions'])} (`{', '.join(lex['multi_post_promotions'])}`)",
            f"- **Standard Native Kazakh Stems Promoted as Novel:** {len(lex['native_kazakh_roots_promoted'])} (`{', '.join(lex['native_kazakh_roots_promoted'])}`)",
            f"- **Genuine Borrowed / Commercial Stems:** {len(lex['genuine_loanword_roots'])} (`{', '.join(lex['genuine_loanword_roots'])}`)",
            "",
            "---",
            "",
            "## 6. Thesis Table-by-Table Verdict & Remediation Matrix",
            "",
            "| Table Label | Chapter (Line) | Claimed N | Verdict | Diagnosis | Remediation Sub-Projects & Action |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )

    for t in report["table_verdicts"]:
        claimed_n = f"{t['claimed_n']:,}" if t["claimed_n"] is not None else "N/A"
        subs = ", ".join(t["remediation_subprojects"])
        lines.append(
            f"| `{t['label']}` | `{t['chapter_file']}:{t['line_number']}` | {claimed_n} | "
            f"**{t['verdict']}** | {t['diagnosis']} | **{subs}:** {t['remediation_action']} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 7. Scalar & Prose Claim Discrepancies",
            "",
            "| Claim ID | Location | Manuscript Claim | On-Disk Artifact Value | Status | Remediation |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )

    for c in report["scalar_claims"]:
        lines.append(
            f"| `{c['claim_id']}` | `{c['location']}` | {c['manuscript_claim']} | "
            f"{c['artifact_value']} | **{c['status']}** | {c['remediation']} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run empirical claims and reproducibility audit across thesis chapters."
    )
    parser.add_argument(
        "--root-dir",
        default=_REPO_ROOT,
        help="Repository root directory (defaults to current project root).",
    )
    parser.add_argument(
        "--output-json",
        default=os.path.join(_REPO_ROOT, "data", "claims_audit_report.json"),
        help="Target output path for structured JSON report.",
    )
    parser.add_argument(
        "--output-md",
        default=os.path.join(_REPO_ROOT, "docs", "reports", "2026-11-12-claims-audit.md"),
        help="Target output path for formatted Markdown report.",
    )
    args = parser.parse_args()

    report = run_full_claims_audit(
        args.root_dir,
        output_json_path=args.output_json,
        output_md_path=args.output_md,
    )
    print(f"Audit complete. Tables audited: {report['summary']['total_tables_audited']}")
    print(f"JSON saved to: {args.output_json}")
    print(f"Markdown report saved to: {args.output_md}")


if __name__ == "__main__":
    main()
