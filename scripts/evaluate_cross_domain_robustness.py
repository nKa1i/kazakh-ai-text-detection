# -*- coding: utf-8 -*-
"""
scripts/evaluate_cross_domain_robustness.py: Phase 4 Cross-Domain Multi-Genre
Robustness Benchmark Evaluation Suite.

Evaluates Stage 1 (Binary AI Detection at active model calibrated threshold) and
Stage 2 (5-Family Closed-Set Attribution & Unseen Calque OOD Detection) across
5 Kazakh genres:
  - news
  - academic
  - official_legal
  - fiction_literature
  - social_casual

Outputs:
  - JSON artifact: data/cross_domain_evaluation_v2.json
  - Markdown/LaTeX report: docs/reports/2026-11-13-phase4-cross-domain-v2-report.md
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.document_detector import ONNXDualStreamDetector
from models.domain_calibrator import (
    DEFAULT_STABILITY_THRESHOLDS,
    DOMAIN_DISPLAY_LABELS,
    ONNX_STABILITY_THRESHOLDS,
    SUPPORTED_DOMAINS,
    DomainCalibrator,
)
from models.generator_profiler import KNOWN_GENERATOR_FAMILIES
from models.heuristic_detector import OfflineHeuristicDetector
from scripts.build_cross_domain_benchmark import build_cross_domain_benchmark_dataset


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate cross-domain multi-genre robustness across 5 Kazakh functional styles."
    )
    parser.add_argument(
        "--benchmark-path",
        type=str,
        default=os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_cross_domain.json"),
        help="Path to the 5-genre cross-domain benchmark JSON.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=os.path.join(PROJECT_ROOT, "data", "cross_domain_evaluation_v2.json"),
        help="Destination path for the evaluation results JSON.",
    )
    parser.add_argument(
        "--output-report",
        type=str,
        default=os.path.join(
            PROJECT_ROOT, "docs", "reports", "2026-11-13-phase4-cross-domain-v2-report.md"
        ),
        help="Destination path for the Markdown/LaTeX benchmark report.",
    )
    parser.add_argument(
        "--no-onnx",
        dest="use_onnx",
        action="store_false",
        default=True,
        help="Use OfflineHeuristicDetector instead of active ONNXDualStreamDetector.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate 2 records per domain (1 human + 1 AI) for fast CI/unit verification.",
    )
    return parser.parse_args(argv)


def _extract_label(record: Dict[str, Any]) -> int:
    if "label" in record and record["label"] is not None:
        return int(record["label"])
    if "is_ai" in record and record["is_ai"] is not None:
        return 1 if bool(record["is_ai"]) else 0
    raise KeyError("Cross-domain benchmark record missing 'label' or 'is_ai'.")


def _select_records_for_run(
    records: List[Dict[str, Any]],
    dry_run: bool = False,
) -> List[Dict[str, Any]]:
    if not dry_run:
        return list(records)

    subset: List[Dict[str, Any]] = []
    for dom in SUPPORTED_DOMAINS:
        dom_recs = [r for r in records if r.get("domain") == dom]
        first_human = next((r for r in dom_recs if _extract_label(r) == 0), None)
        first_ai = next((r for r in dom_recs if _extract_label(r) == 1), None)
        if first_human is not None:
            subset.append(first_human)
        if first_ai is not None:
            subset.append(first_ai)
    return subset


def evaluate_cross_domain_benchmark(
    records: List[Dict[str, Any]],
    detector: Optional[Any] = None,
    calibrator: Optional[DomainCalibrator] = None,
    dry_run: bool = False,
    use_onnx: bool = True,
) -> Dict[str, Any]:
    """
    Runs batched document inference and computes per-domain and aggregate metrics.
    """
    if detector is not None:
        active_detector = detector
    elif use_onnx:
        active_detector = ONNXDualStreamDetector()
        if not getattr(active_detector, "is_onnx_active", False):
            err = getattr(active_detector, "_last_inference_error", "ONNX Runtime session inactive")
            raise RuntimeError(f"Phase 4 evaluator requires active ONNX session: {err}")
    else:
        active_detector = OfflineHeuristicDetector(calibrated_threshold=0.9980)

    is_onnx_detector = isinstance(active_detector, ONNXDualStreamDetector)
    threshold = float(active_detector.calibrated_threshold)
    active_calibrator = calibrator or DomainCalibrator(
        default_threshold=threshold,
        max_safe_fpr=0.05,
        stability_thresholds=ONNX_STABILITY_THRESHOLDS if is_onnx_detector else DEFAULT_STABILITY_THRESHOLDS,
    )
    eval_records = _select_records_for_run(records, dry_run=dry_run)

    per_domain_raw: Dict[str, List[Dict[str, Any]]] = {d: [] for d in SUPPORTED_DOMAINS}
    all_items: List[Dict[str, Any]] = []
    all_y_true: List[int] = []
    all_y_scores: List[float] = []
    all_known_total = 0
    all_known_correct = 0
    all_unseen_total = 0
    all_unseen_hits = 0

    for rec in eval_records:
        dom = rec["domain"]
        label = _extract_label(rec)
        gen = str(rec.get("generator", "unknown"))
        doc_res = active_detector.predict_document(rec["text"])
        if is_onnx_detector and detector is None and getattr(active_detector, "_last_inference_backend", None) != "onnx":
            raise RuntimeError(
                "Phase 4 ONNX detector fell back unexpectedly to backend="
                f"{getattr(active_detector, '_last_inference_backend', None)}"
            )
        prob = float(doc_res.document_ai_probability)
        prof = doc_res.generator_profile or {}

        item = {
            "label": label,
            "score": prob,
            "generator": gen,
            "predicted_family": str(prof.get("predicted_family", "")),
            "is_unseen_generator": bool(prof.get("is_unseen_generator", False)),
        }
        per_domain_raw[dom].append(item)
        all_items.append(item)
        all_y_true.append(label)
        all_y_scores.append(prob)

    if is_onnx_detector:
        inference_backend = str(getattr(active_detector, "_last_inference_backend", None) or "onnx")
    else:
        inference_backend = "heuristic"

    per_domain_results: Dict[str, Dict[str, Any]] = {}
    for dom in SUPPORTED_DOMAINS:
        items = per_domain_raw[dom]
        y_true = [it["label"] for it in items]
        y_scores = [it["score"] for it in items]

        dom_metrics = active_calibrator.evaluate_domain_predictions(dom, y_true, y_scores)
        curve = active_calibrator.compute_threshold_stability_curve(y_true, y_scores)

        known_items = [it for it in items if it["generator"] in KNOWN_GENERATOR_FAMILIES]
        known_correct = sum(
            1
            for it in known_items
            if it["predicted_family"] == it["generator"] and not it["is_unseen_generator"]
        )
        attr_acc: Optional[float] = (
            round(known_correct / float(len(known_items)), 4) if known_items else None
        )

        unseen_items = [
            it for it in items if it["label"] == 1 and it["generator"] not in KNOWN_GENERATOR_FAMILIES
        ]
        unseen_hits = sum(1 for it in unseen_items if it["is_unseen_generator"])
        unseen_recall: Optional[float] = (
            round(unseen_hits / float(len(unseen_items)), 4) if unseen_items else None
        )

        all_known_total += len(known_items)
        all_known_correct += known_correct
        all_unseen_total += len(unseen_items)
        all_unseen_hits += unseen_hits

        dom_dict = dom_metrics.to_dict()
        dom_dict["genre_label"] = DOMAIN_DISPLAY_LABELS[dom]["en"]
        dom_dict["num_records"] = len(items)
        dom_dict["attribution_accuracy"] = attr_acc
        dom_dict["unseen_ood_recall"] = unseen_recall
        dom_dict["transfer_gap_auc"] = 0.0
        dom_dict["threshold_stability_curve"] = [pt.to_dict() for pt in curve]
        per_domain_results[dom] = dom_dict

    news_auc = per_domain_results["news"]["roc_auc"]
    for dom in SUPPORTED_DOMAINS:
        per_domain_results[dom]["transfer_gap_auc"] = round(
            float(news_auc - per_domain_results[dom]["roc_auc"]), 4
        )

    agg_metrics = active_calibrator.evaluate_domain_predictions("aggregate", all_y_true, all_y_scores)
    agg_curve = active_calibrator.compute_threshold_stability_curve(all_y_true, all_y_scores)
    agg_dict = agg_metrics.to_dict()
    agg_attr_acc: Optional[float] = (
        round(all_known_correct / float(all_known_total), 4) if all_known_total > 0 else None
    )
    agg_unseen_recall: Optional[float] = (
        round(all_unseen_hits / float(all_unseen_total), 4) if all_unseen_total > 0 else None
    )
    agg_dict["attribution_accuracy"] = agg_attr_acc
    agg_dict["unseen_ood_recall"] = agg_unseen_recall
    agg_dict["known_generator_samples"] = all_known_total
    agg_dict["unseen_ai_samples"] = all_unseen_total
    agg_dict["max_transfer_gap_auc"] = round(
        max(abs(per_domain_results[d]["transfer_gap_auc"]) for d in SUPPORTED_DOMAINS), 4
    )
    agg_curve_dicts = [pt.to_dict() for pt in agg_curve]
    agg_dict["threshold_stability_curve"] = agg_curve_dicts

    unseen_generator_breakdown: Dict[str, Dict[str, Any]] = {}
    for gen_name in sorted({it["generator"] for it in all_items}):
        gen_items = [it for it in all_items if it["generator"] == gen_name]
        n_gen = len(gen_items)
        fam_counts: Dict[str, int] = {}
        for it in gen_items:
            fam = it["predicted_family"] or "unknown"
            fam_counts[fam] = fam_counts.get(fam, 0) + 1
        unseen_generator_breakdown[gen_name] = {
            "count": n_gen,
            "is_ai": any(it["label"] == 1 for it in gen_items),
            "in_known_profiler_families": gen_name in KNOWN_GENERATOR_FAMILIES,
            "mean_ai_probability": round(sum(it["score"] for it in gen_items) / float(n_gen), 4),
            "predicted_ai_rate": round(
                sum(1 for it in gen_items if it["score"] >= threshold) / float(n_gen), 4
            ),
            "ood_flag_rate": round(
                sum(1 for it in gen_items if it["is_unseen_generator"]) / float(n_gen), 4
            ),
            "predicted_family_counts": dict(sorted(fam_counts.items())),
        }

    return {
        "benchmark_version": "kazai_bench_v2" if is_onnx_detector else "phase4_v1",
        "inference_backend": inference_backend,
        "calibrated_threshold": round(threshold, 4),
        "attribution_accuracy": agg_attr_acc,
        "dry_run": bool(dry_run),
        "total_evaluated": len(eval_records),
        "per_domain": per_domain_results,
        "aggregate": agg_dict,
        "threshold_stability_curve": agg_curve_dicts,
        "unseen_generator_breakdown": unseen_generator_breakdown,
    }


def _fmt_pct(val: Optional[float], decimals: int = 1) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100.0:.{decimals}f}%"


def _fmt_pct_tex(val: Optional[float], decimals: int = 1) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100.0:.{decimals}f}\\%"


def render_cross_domain_markdown_report(results: Dict[str, Any]) -> str:
    """
    Renders a publication-grade Markdown and LaTeX benchmark report (zero emojis).
    """
    tau = float(results.get("calibrated_threshold", 0.25))
    backend = str(results.get("inference_backend", "onnx"))
    total_n = int(results.get("total_evaluated", 500))
    per_dom = results.get("per_domain", {})
    agg = results.get("aggregate", {})
    curve = results.get("threshold_stability_curve") or agg.get("threshold_stability_curve", [])
    gen_breakdown = results.get("unseen_generator_breakdown", {})

    tau_min = min((pt["threshold"] for pt in curve), default=tau)
    tau_max = max((pt["threshold"] for pt in curve), default=tau)

    lines = [
        "# Phase 4: Cross-Domain Multi-Genre Robustness Benchmark Report",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Inference Backend:** `{backend}`",
        f"- **Evaluated Documents:** {total_n} across 5 functional Kazakh genres (`news`, `academic`, `official_legal`, `fiction_literature`, `social_casual`)",
        f"- **Global Calibrated Threshold:** `tau = {tau:.4f}`",
        f"- **Aggregate ROC-AUC:** `{agg.get('roc_auc', 0.0):.4f}`",
        f"- **Aggregate FPR@95%TPR:** `{agg.get('fpr_at_95_tpr', 0.0):.4f}`",
        f"- **Aggregate Macro-F1 (at tau = {tau:.4f}):** `{agg.get('f1_score', 0.0):.4f}`",
        f"- **Closed-Set 5-Family Attribution Accuracy (where labeled):** `{_fmt_pct(agg.get('attribution_accuracy'), decimals=2)}` (known-family samples: `{agg.get('known_generator_samples', 0)}`)",
        f"- **Unseen Generator OOD Flag Recall:** `{_fmt_pct(agg.get('unseen_ood_recall'), decimals=2)}` (unseen AI samples: `{agg.get('unseen_ai_samples', 0)}`)",
        "",
        "---",
        "",
        "## 2. Per-Domain Robustness & Transfer Gap Table",
        "",
        "| Domain Key | Genre Name | N | ROC-AUC | FPR@95%TPR | Macro-F1 | Accuracy | Transfer Gap vs News | Attribution Acc | Unseen OOD Recall |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for dom in SUPPORTED_DOMAINS:
        m = per_dom.get(dom, {})
        lines.append(
            f"| `{dom}` | {m.get('genre_label', dom)} | {m.get('num_records', 0)} | "
            f"{m.get('roc_auc', 0.0):.4f} | {m.get('fpr_at_95_tpr', 0.0):.4f} | "
            f"{m.get('f1_score', 0.0):.4f} | {m.get('accuracy', 0.0):.4f} | "
            f"{m.get('transfer_gap_auc', 0.0):+.4f} | {_fmt_pct(m.get('attribution_accuracy'))} | "
            f"{_fmt_pct(m.get('unseen_ood_recall'))} |"
        )

    lines.extend(
        [
            f"| **Aggregate** | **All 5 Genres** | **{total_n}** | "
            f"**{agg.get('roc_auc', 0.0):.4f}** | **{agg.get('fpr_at_95_tpr', 0.0):.4f}** | "
            f"**{agg.get('f1_score', 0.0):.4f}** | **{agg.get('accuracy', 0.0):.4f}** | "
            f"**{agg.get('max_transfer_gap_auc', 0.0):.4f} (max)** | "
            f"**{_fmt_pct(agg.get('attribution_accuracy'))}** | "
            f"**{_fmt_pct(agg.get('unseen_ood_recall'))}** |",
            "",
            "---",
            "",
            f"## 3. Threshold Calibration Stability Curve (`tau in [{tau_min:.2f}, {tau_max:.2f}]`)",
            "",
            "| Threshold (`tau`) | Aggregate FPR | Aggregate TPR | Aggregate Macro-F1 |",
            "| :---: | :---: | :---: | :---: |",
        ]
    )

    for pt in curve:
        lines.append(
            f"| `{pt['threshold']:.4f}` | {pt['fpr']:.4f} | {pt['tpr']:.4f} | {pt['f1_score']:.4f} |"
        )

    if gen_breakdown:
        lines.extend(
            [
                "",
                "---",
                "",
                "## 4. Per-Generator Detection & OOD Breakdown",
                "",
                "| Generator | N | Is AI | In Known 5-Family Set | Mean AI Prob | Predicted AI Rate | OOD Flag Rate |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for gen_name, stats in gen_breakdown.items():
            lines.append(
                f"| `{gen_name}` | {stats['count']} | {stats['is_ai']} | "
                f"{stats['in_known_profiler_families']} | {stats['mean_ai_probability']:.4f} | "
                f"{stats['predicted_ai_rate']:.4f} | {stats['ood_flag_rate']:.4f} |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. LaTeX Table Artifact for Manuscript Inclusion",
            "",
            "```latex",
            "\\begin{table}[htbp]",
            "\\centering",
            f"\\caption{{Cross-Domain Multi-Genre Robustness Benchmark Across Five Kazakh Functional Styles ($\\tau = {tau:.4f}$, backend={backend}).}}",
            "\\label{tab:phase4_cross_domain_robustness}",
            "\\begin{tabular}{lcccccc}",
            "\\hline",
            "\\textbf{Genre / Domain} & \\textbf{ROC-AUC} & \\textbf{FPR@95\\%TPR} & \\textbf{Macro-F1} & \\textbf{Acc.} & \\textbf{$\\Delta$ AUC vs. News} & \\textbf{Unseen OOD Recall} \\\\",
            "\\hline",
        ]
    )

    for dom in SUPPORTED_DOMAINS:
        m = per_dom.get(dom, {})
        lines.append(
            f"{m.get('genre_label', dom)} & {m.get('roc_auc', 0.0):.4f} & "
            f"{m.get('fpr_at_95_tpr', 0.0):.4f} & {m.get('f1_score', 0.0):.4f} & "
            f"{m.get('accuracy', 0.0):.4f} & {m.get('transfer_gap_auc', 0.0):+.4f} & "
            f"{_fmt_pct_tex(m.get('unseen_ood_recall'))} \\\\"
        )

    lines.extend(
        [
            "\\hline",
            f"\\textbf{{Aggregate / Mean}} & \\textbf{{{agg.get('roc_auc', 0.0):.4f}}} & "
            f"\\textbf{{{agg.get('fpr_at_95_tpr', 0.0):.4f}}} & \\textbf{{{agg.get('f1_score', 0.0):.4f}}} & "
            f"\\textbf{{{agg.get('accuracy', 0.0):.4f}}} & \\textbf{{{agg.get('max_transfer_gap_auc', 0.0):.4f}}} & "
            f"\\textbf{{{_fmt_pct_tex(agg.get('unseen_ood_recall'))}}} \\\\",
            "\\hline",
            "\\end{tabular}",
            "\\end{table}",
            "```",
            "",
        ]
    )

    return "\n".join(lines)


def run_cross_domain_evaluation(
    benchmark_path: str = os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_cross_domain.json"),
    output_json: str = os.path.join(PROJECT_ROOT, "data", "cross_domain_evaluation_v2.json"),
    output_report: str = os.path.join(
        PROJECT_ROOT, "docs", "reports", "2026-11-13-phase4-cross-domain-v2-report.md"
    ),
    dry_run: bool = False,
    use_onnx: bool = True,
) -> Dict[str, Any]:
    if not os.path.isfile(benchmark_path):
        build_cross_domain_benchmark_dataset(output_path=benchmark_path)

    with open(benchmark_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    results = evaluate_cross_domain_benchmark(records, dry_run=dry_run, use_onnx=use_onnx)
    report_md = render_cross_domain_markdown_report(results)

    os.makedirs(os.path.dirname(os.path.abspath(output_json)), exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    os.makedirs(os.path.dirname(os.path.abspath(output_report)), exist_ok=True)
    with open(output_report, "w", encoding="utf-8") as f:
        f.write(report_md)

    return results


if __name__ == "__main__":
    cli_args = parse_args()
    summary = run_cross_domain_evaluation(
        benchmark_path=cli_args.benchmark_path,
        output_json=cli_args.output_json,
        output_report=cli_args.output_report,
        dry_run=cli_args.dry_run,
        use_onnx=cli_args.use_onnx,
    )
    print(
        json.dumps(
            {
                "inference_backend": summary["inference_backend"],
                "calibrated_threshold": summary["calibrated_threshold"],
                "total_evaluated": summary["total_evaluated"],
                "dry_run": summary["dry_run"],
                "aggregate_roc_auc": summary["aggregate"]["roc_auc"],
                "aggregate_fpr_at_95_tpr": summary["aggregate"]["fpr_at_95_tpr"],
                "aggregate_f1": summary["aggregate"]["f1_score"],
            },
            indent=2,
        )
    )
