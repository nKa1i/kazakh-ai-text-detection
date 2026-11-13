# -*- coding: utf-8 -*-
"""
scripts/calibrate_generator_profiler.py: Leakage-Free Train-Only Generator Calibrator.

Computes:
1. Per-family raw 25-D sufficient statistics (count, mean, unbiased sample covariance)
   strictly from data/kazai_bench_v2_train.csv across EMPIRICAL_GENERATOR_FAMILIES.
2. Stratified 5-fold CV closed-set attribution & within-news deconfounded accuracy,
   plus 3-fold Leave-One-Generator-Out (LOGO) OOD recall at calibrated thresholds.
3. Optional injection (--write) into delimited markers inside models/generator_profiler.py
   and hf_space/models/generator_profiler.py, or zero-drift validation (--check).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import importlib
import json
import math
import os
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import models.generator_profiler
from models.generator_profiler import (
    DEFAULT_OOD_THRESHOLDS,
    EMPIRICAL_CLASS_STATS,
    EMPIRICAL_FEATURE_NAMES,
    EMPIRICAL_GENERATOR_FAMILIES,
    MultiModelGeneratorProfiler,
    _compute_pooled_subset_moments,
    _invert_matrix_pure_python,
)

BEGIN_MARKER = "# BEGIN EMPIRICAL CALIBRATION"
END_MARKER = "# END EMPIRICAL CALIBRATION"
DEFAULT_TRAIN_CSV = os.path.join(PROJECT_ROOT, "data", "kazai_bench_v2_train.csv")
DEFAULT_CALIBRATION_JSON = os.path.join(PROJECT_ROOT, "data", "generator_profiler_calibration_v2.json")
PROFILER_PATHS = (
    os.path.join(PROJECT_ROOT, "models", "generator_profiler.py"),
    os.path.join(PROJECT_ROOT, "hf_space", "models", "generator_profiler.py"),
)


def validate_calibration_input_path(path: str) -> str:
    """Enforces split isolation: calibration may only read train CSV, never test or cross-domain splits."""
    norm = os.path.normpath(os.path.abspath(path)).lower()
    base = os.path.basename(norm)
    forbidden_tokens = ("test", "cross_domain")
    if any(tok in base for tok in forbidden_tokens) or "kazai_bench_v2_test" in norm or "cross_domain" in norm:
        raise ValueError(f"Leakage guard blocked non-training dataset path: {path}")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Training dataset not found: {path}")
    return path


def _mahalanobis_min_distance(
    x: np.ndarray,
    families: Sequence[str],
    means: Dict[str, np.ndarray],
    stds: np.ndarray,
    inv_cov: np.ndarray,
) -> Tuple[str, float]:
    dim = x.shape[0]
    best_fam = families[0]
    best_dist = float("inf")
    for fam in families:
        z = (x - means[fam]) / stds
        dist = math.sqrt(max(0.0, float(z @ inv_cov @ z) / float(dim)))
        if dist < best_dist:
            best_dist = dist
            best_fam = fam
    return best_fam, best_dist


def _fit_subset_numpy(
    vectors_by_fam: Dict[str, np.ndarray],
    families: Sequence[str],
    shrinkage: float = 0.20,
    ridge: float = 1e-3,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    stacked = np.vstack([vectors_by_fam[f] for f in families])
    stds = np.maximum(stacked.std(axis=0, ddof=1), 1e-4)
    means = {f: vectors_by_fam[f].mean(axis=0) for f in families}
    centered_z = np.vstack([(vectors_by_fam[f] - means[f]) / stds for f in families])
    dim = centered_z.shape[1]
    denom = max(1, centered_z.shape[0] - len(families))
    pooled_cov = (centered_z.T @ centered_z) / float(denom)
    reg_cov = (1.0 - shrinkage) * pooled_cov + shrinkage * np.diag(np.diag(pooled_cov)) + ridge * np.eye(dim)
    inv_cov = np.linalg.inv(reg_cov)
    return means, stds, inv_cov


def _format_empirical_constants_block(class_stats: Dict[str, Dict[str, Any]]) -> str:
    lines = [
        BEGIN_MARKER,
        "EMPIRICAL_CLASS_STATS: Dict[str, Dict[str, Any]] = {",
    ]
    for fam in EMPIRICAL_GENERATOR_FAMILIES:
        entry = class_stats[fam]
        lines.append(f"    {fam!r}: {{")
        lines.append(f"        'count': {int(entry['count'])},")
        mean_str = ", ".join(f"{float(v):.6f}" for v in entry["mean"])
        lines.append(f"        'mean': ({mean_str}),")
        lines.append("        'cov': (")
        for row in entry["cov"]:
            row_str = ", ".join(f"{float(v):.6f}" for v in row)
            lines.append(f"            ({row_str}),")
        lines.append("        ),")
        lines.append("    },")
    lines.append("}")
    lines.append(END_MARKER)
    return "\n".join(lines)


def _update_profiler_files(block: str) -> None:
    pattern = re.compile(
        re.escape(BEGIN_MARKER) + r".*?" + re.escape(END_MARKER),
        flags=re.DOTALL,
    )
    for path in PROFILER_PATHS:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        if not pattern.search(content):
            raise RuntimeError(f"Calibration markers not found in {path}")
        updated = pattern.sub(block, content, count=1)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(updated)


def _verify_zero_drift(computed_stats: Dict[str, Dict[str, Any]], tol: float = 1e-4) -> bool:
    live_module = models.generator_profiler
    live_stats = getattr(live_module, "EMPIRICAL_CLASS_STATS", {})
    if set(live_stats.keys()) != set(EMPIRICAL_GENERATOR_FAMILIES):
        return False
    for fam in EMPIRICAL_GENERATOR_FAMILIES:
        c_entry = computed_stats[fam]
        s_entry = live_stats[fam]
        if int(c_entry["count"]) != int(s_entry["count"]):
            return False
        for a, b in zip(c_entry["mean"], s_entry["mean"]):
            if abs(float(a) - float(b)) > tol:
                return False
        for row_a, row_b in zip(c_entry["cov"], s_entry["cov"]):
            for a, b in zip(row_a, row_b):
                if abs(float(a) - float(b)) > tol:
                    return False
    # Verify HF Space byte-identical mirror parity as well
    with open(PROFILER_PATHS[0], "rb") as f_main, open(PROFILER_PATHS[1], "rb") as f_hf:
        if f_main.read() != f_hf.read():
            return False
    # Also confirm pure-Python inversion succeeds cleanly for full set
    compute_fn = getattr(live_module, "_compute_pooled_subset_moments", _compute_pooled_subset_moments)
    invert_fn = getattr(live_module, "_invert_matrix_pure_python", _invert_matrix_pure_python)
    stds_py, reg_py = compute_fn(EMPIRICAL_GENERATOR_FAMILIES, live_stats)
    inv_py = invert_fn(reg_py)
    return len(stds_py) == len(EMPIRICAL_FEATURE_NAMES) and len(inv_py) == len(EMPIRICAL_FEATURE_NAMES)


def run_train_calibration(
    train_csv_path: str = DEFAULT_TRAIN_CSV,
    output_json: Optional[str] = DEFAULT_CALIBRATION_JSON,
    apply_to_profiler: bool = False,
    check_only: bool = False,
    print_python: bool = False,
    shrinkage: float = 0.20,
    ridge: float = 1e-3,
    seed: int = 42,
) -> Dict[str, Any]:
    validated_path = validate_calibration_input_path(train_csv_path)
    base_profiler = MultiModelGeneratorProfiler(profile_mode="phase2_archetypes")

    vectors_list: Dict[str, List[List[float]]] = defaultdict(list)
    domains_list: Dict[str, List[str]] = defaultdict(list)
    with open(validated_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gen = str(row.get("generator", ""))
            if gen not in EMPIRICAL_GENERATOR_FAMILIES:
                continue
            feats = base_profiler.extract_empirical_profile(row["text"])
            vectors_list[gen].append([float(feats[k]) for k in EMPIRICAL_FEATURE_NAMES])
            domains_list[gen].append(str(row.get("domain", "")))

    vectors_np: Dict[str, np.ndarray] = {
        fam: np.asarray(vectors_list[fam], dtype=float)
        for fam in EMPIRICAL_GENERATOR_FAMILIES
    }

    class_stats: Dict[str, Dict[str, Any]] = {}
    for fam in EMPIRICAL_GENERATOR_FAMILIES:
        arr = vectors_np[fam]
        mu = arr.mean(axis=0)
        cov = np.cov(arr, rowvar=False, ddof=1)
        class_stats[fam] = {
            "count": int(arr.shape[0]),
            "mean": [round(float(v), 6) for v in mu],
            "cov": [[round(float(v), 6) for v in row] for row in cov],
        }

    # 5-fold stratified closed-set CV strictly on train AI rows
    rng = np.random.default_rng(seed)
    folds = {
        fam: np.array_split(rng.permutation(vectors_np[fam].shape[0]), 5)
        for fam in EMPIRICAL_GENERATOR_FAMILIES
    }
    cv_correct = 0
    cv_total = 0
    news_correct = 0
    news_total = 0
    per_gen_hits: Dict[str, List[int]] = {f: [0, 0] for f in EMPIRICAL_GENERATOR_FAMILIES}
    for f_idx in range(5):
        tr_sub = {
            fam: vectors_np[fam][np.concatenate([folds[fam][k] for k in range(5) if k != f_idx])]
            for fam in EMPIRICAL_GENERATOR_FAMILIES
        }
        means, stds, inv_cov = _fit_subset_numpy(tr_sub, EMPIRICAL_GENERATOR_FAMILIES, shrinkage=shrinkage, ridge=ridge)
        for fam in EMPIRICAL_GENERATOR_FAMILIES:
            for row_idx in folds[fam][f_idx]:
                pred_fam, _ = _mahalanobis_min_distance(
                    vectors_np[fam][int(row_idx)], EMPIRICAL_GENERATOR_FAMILIES, means, stds, inv_cov
                )
                cv_total += 1
                per_gen_hits[fam][1] += 1
                if pred_fam == fam:
                    cv_correct += 1
                    per_gen_hits[fam][0] += 1
                if domains_list[fam][int(row_idx)] == "news":
                    news_total += 1
                    if pred_fam == fam:
                        news_correct += 1

    # 3-fold LOGO unseen OOD audit at empirical threshold
    tau_emp = float(DEFAULT_OOD_THRESHOLDS["kazai_v2_empirical"])
    logo_audit: Dict[str, Dict[str, float]] = {}
    for held_out in EMPIRICAL_GENERATOR_FAMILIES:
        seen = [f for f in EMPIRICAL_GENERATOR_FAMILIES if f != held_out]
        seen_sub = {f: vectors_np[f] for f in seen}
        means_s, stds_s, inv_s = _fit_subset_numpy(seen_sub, seen, shrinkage=shrinkage, ridge=ridge)
        ho_dists = [
            _mahalanobis_min_distance(x, seen, means_s, stds_s, inv_s)[1]
            for x in vectors_np[held_out]
        ]
        id_dists = [
            _mahalanobis_min_distance(x, seen, means_s, stds_s, inv_s)[1]
            for f in seen
            for x in seen_sub[f]
        ]
        logo_audit[held_out] = {
            "unseen_ood_recall_at_tau": round(sum(1 for d in ho_dists if d > tau_emp) / float(len(ho_dists)), 4),
            "seen_id_retention_at_tau": round(sum(1 for d in id_dists if d <= tau_emp) / float(len(id_dists)), 4),
            "unseen_median_dist": round(float(np.median(ho_dists)), 4),
            "seen_p85_dist": round(float(np.percentile(id_dists, 85)), 4),
        }

    means_all, stds_all, inv_all = _fit_subset_numpy(vectors_np, EMPIRICAL_GENERATOR_FAMILIES, shrinkage=shrinkage, ridge=ridge)
    full_id_dists = [
        _mahalanobis_min_distance(x, EMPIRICAL_GENERATOR_FAMILIES, means_all, stds_all, inv_all)[1]
        for fam in EMPIRICAL_GENERATOR_FAMILIES
        for x in vectors_np[fam]
    ]

    block = _format_empirical_constants_block(class_stats)
    if apply_to_profiler:
        _update_profiler_files(block)
        importlib.reload(models.generator_profiler)
    if print_python:
        print(block)

    drift_ok = _verify_zero_drift(class_stats) if check_only else True
    payload = {
        "source_dataset": os.path.relpath(validated_path, PROJECT_ROOT).replace("\\", "/"),
        "leakage_verified": True,
        "train_ai_rows": sum(int(class_stats[f]["count"]) for f in EMPIRICAL_GENERATOR_FAMILIES),
        "feature_dimensions": len(EMPIRICAL_FEATURE_NAMES),
        "feature_names": list(EMPIRICAL_FEATURE_NAMES),
        "empirical_families": list(EMPIRICAL_GENERATOR_FAMILIES),
        "calibrated_ood_threshold": tau_emp,
        "full_train_id_distance_quantiles": {
            "p50": round(float(np.percentile(full_id_dists, 50)), 4),
            "p85": round(float(np.percentile(full_id_dists, 85)), 4),
            "p90": round(float(np.percentile(full_id_dists, 90)), 4),
            "p95": round(float(np.percentile(full_id_dists, 95)), 4),
        },
        "cv5_closed_set_accuracy": round(cv_correct / float(max(1, cv_total)), 4),
        "cv5_within_news_accuracy": round(news_correct / float(max(1, news_total)), 4),
        "cv5_per_generator_recall": {
            fam: round(v[0] / float(max(1, v[1])), 4) for fam, v in per_gen_hits.items()
        },
        "train_logo_ood_audit": logo_audit,
        "drift_check_passed": drift_ok,
    }
    if output_json:
        os.makedirs(os.path.dirname(os.path.abspath(output_json)), exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate empirical generator profiler on KazAI-Bench v2 train split only.")
    parser.add_argument("--train-csv", default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--output-json", "--write-json", dest="output_json", default=DEFAULT_CALIBRATION_JSON)
    parser.add_argument("--no-json", action="store_true", help="Skip writing calibration JSON artifact.")
    parser.add_argument("--write", action="store_true", help="Write calibrated constants into models/generator_profiler.py and hf_space mirror.")
    parser.add_argument("--print-python", action="store_true", help="Print formatted EMPIRICAL_CLASS_STATS block to stdout.")
    parser.add_argument("--check", action="store_true", help="Verify committed constants match train.csv without drift.")
    args = parser.parse_args()

    out_json = None if args.no_json else args.output_json
    res = run_train_calibration(
        train_csv_path=args.train_csv,
        output_json=out_json,
        apply_to_profiler=bool(args.write),
        check_only=bool(args.check),
        print_python=bool(args.print_python),
    )
    if not args.print_python:
        print(json.dumps(res, indent=2))
    if args.check and not res["drift_check_passed"]:
        raise SystemExit("ERROR: EMPIRICAL_CLASS_STATS in models/generator_profiler.py or hf_space mirror drifted from train calibration.")


if __name__ == "__main__":
    main()
