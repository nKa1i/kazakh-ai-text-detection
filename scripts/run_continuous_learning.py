# -*- coding: utf-8 -*-
"""
scripts/run_continuous_learning.py: Unified CLI runner for Track 1 Continuous Learning Loop.

Consolidates:
  1. Verified staged batch replay (data/social_staged_v2/batch_*.json)
  2. Persistent candidate root buffer serialization (data/sentinel_buffer_v2.json)
  3. High-confidence morphophonological root promotion (data/discovered_lexicon_v2.json)
  4. Before-vs-After social media evaluation & Phase 4 cross-domain shadow benchmark regression guard
  5. Audit JSON (data/continuous_learning_eval_v2.json) and LaTeX/Markdown report generation
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, Optional, Sequence

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.continuous_evaluator import ContinuousLearningEvaluator
from models.fst_sentinel import AutoFSTSentinel
from models.heuristic_detector import OfflineHeuristicDetector


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Track 1 Automated Continuous Learning Loop and Before-vs-After Evaluation."
    )
    parser.add_argument(
        "--staged-dir",
        type=str,
        default="data/social_staged_v2",
        help="Directory containing verified staged social batches (default: data/social_staged_v2).",
    )
    parser.add_argument(
        "--benchmark-path",
        type=str,
        default="data/kazai_bench_v2_cross_domain.json",
        help="Path to Phase 4 cross-domain benchmark JSON (default: data/kazai_bench_v2_cross_domain.json).",
    )
    parser.add_argument(
        "--lexicon-path",
        type=str,
        default="data/discovered_lexicon_v2.json",
        help="Path to discovered FST lexicon JSON (default: data/discovered_lexicon_v2.json).",
    )
    parser.add_argument(
        "--buffer-path",
        type=str,
        default="data/sentinel_buffer_v2.json",
        help="Path to persistent candidate buffer JSON (default: data/sentinel_buffer_v2.json).",
    )
    parser.add_argument(
        "--audit-path",
        type=str,
        default="data/sentinel_audit_v2.json",
        help="Path to sentinel audit log JSON (default: data/sentinel_audit_v2.json).",
    )
    parser.add_argument(
        "--eval-output",
        type=str,
        default="data/continuous_learning_eval_v2.json",
        help="Destination path for Before-vs-After evaluation JSON (default: data/continuous_learning_eval_v2.json).",
    )
    parser.add_argument(
        "--report-output",
        type=str,
        default="docs/reports/2026-11-13-track1-continuous-learning-v2-report.md",
        help="Destination path for publication Markdown/LaTeX report.",
    )
    parser.add_argument(
        "--min-posts",
        type=int,
        default=3,
        help="Minimum distinct posts for standard cross-post promotion (default: 3).",
    )
    parser.add_argument(
        "--min-affixes",
        type=int,
        default=2,
        help="Minimum distinct affixes for standard cross-post promotion (default: 2).",
    )
    parser.add_argument(
        "--fast-track-min-posts",
        type=int,
        default=2,
        help="Minimum distinct posts for strict voiceless assimilation fast-track (default: 2).",
    )
    parser.add_argument(
        "--fast-track-min-occurrences",
        type=int,
        default=2,
        help="Minimum total occurrences for strict voiceless assimilation fast-track (default: 2).",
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
        help="Run pipeline in dry-run mode without mutating disk files.",
    )
    return parser.parse_args(argv)


def run_continuous_learning_pipeline(
    staged_dir: str = "data/social_staged_v2",
    benchmark_path: str = "data/kazai_bench_v2_cross_domain.json",
    lexicon_path: str = "data/discovered_lexicon_v2.json",
    buffer_path: str = "data/sentinel_buffer_v2.json",
    audit_path: str = "data/sentinel_audit_v2.json",
    eval_output_path: str = "data/continuous_learning_eval_v2.json",
    report_output_path: str = "docs/reports/2026-11-13-track1-continuous-learning-v2-report.md",
    min_posts: int = 3,
    min_affixes: int = 2,
    fast_track_min_posts: int = 2,
    fast_track_min_occurrences: int = 2,
    use_onnx: bool = True,
    dry_run: bool = False,
    dry_run_benchmark: bool = False,
) -> Dict[str, Any]:
    """
    Executes the complete continuous learning loop:
      1. Replays verified batches in staged_dir through AutoFSTSentinel.
      2. Persists candidate buffer and promoted roots.
      3. Runs Before-vs-After social evaluation and shadow benchmark verification.
    """
    sentinel_detector = None if use_onnx else OfflineHeuristicDetector(calibrated_threshold=0.9980)
    sentinel = AutoFSTSentinel(
        detector=sentinel_detector,
        lexicon_path=lexicon_path,
        audit_path=audit_path,
        buffer_path=buffer_path,
        min_distinct_posts=min_posts,
        min_distinct_affixes=min_affixes,
        fast_track_min_posts=fast_track_min_posts,
        fast_track_min_occurrences=fast_track_min_occurrences,
        dry_run=dry_run,
    )
    if use_onnx and not getattr(sentinel.detector, "is_onnx_active", False):
        err = getattr(sentinel.detector, "_last_inference_error", "ONNX Runtime session inactive")
        raise RuntimeError(
            f"Continuous learning pipeline requires active ONNXDualStreamDetector in Stage 1: {err}"
        )
    sentinel_stats = sentinel.replay_staged_batches(staged_dir=staged_dir, force_replay=True)

    evaluator = ContinuousLearningEvaluator(
        staged_dir=staged_dir,
        benchmark_path=benchmark_path,
        lexicon_path=lexicon_path,
        buffer_path=buffer_path,
        eval_output_path=eval_output_path,
        report_output_path=report_output_path,
        use_onnx=use_onnx,
    )
    eval_payload = evaluator.run_evaluation(
        dry_run_benchmark=dry_run or dry_run_benchmark,
        persist_outputs=not dry_run,
    )

    return {
        "sentinel_stats": sentinel_stats.to_dict(),
        "evaluation": eval_payload,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    result = run_continuous_learning_pipeline(
        staged_dir=args.staged_dir,
        benchmark_path=args.benchmark_path,
        lexicon_path=args.lexicon_path,
        buffer_path=args.buffer_path,
        audit_path=args.audit_path,
        eval_output_path=args.eval_output,
        report_output_path=args.report_output,
        min_posts=args.min_posts,
        min_affixes=args.min_affixes,
        fast_track_min_posts=args.fast_track_min_posts,
        fast_track_min_occurrences=args.fast_track_min_occurrences,
        use_onnx=args.use_onnx,
        dry_run=args.dry_run,
    )
    st = result["sentinel_stats"]
    ev_soc = result["evaluation"]["social_adaptation"]
    ev_ben = result["evaluation"]["shadow_benchmark"]

    print("=" * 68)
    print("       TRACK 1: AUTOMATED CONTINUOUS LEARNING LOOP SUMMARY")
    print("=" * 68)
    print(f"Inference Backend:            {result['evaluation'].get('inference_backend', 'onnx')}")
    print(f"Batches Replayed:             {st['batches_processed']}")
    print(f"Verified Comments Scored:     {st['comments_scored']}")
    print(f"AI Spam Rejected:             {st['ai_spam_rejected']}")
    print(f"Promoted Novel Stems:         {len(st['promoted_stems'])} {st['promoted_stems']}")
    print(f"Pending Buffer Candidates:    {st['pending_buffer_size']}")
    print(f"Social OOV Reduction:         {ev_soc['oov_stems_before']} -> {ev_soc['oov_stems_after']} (-{ev_soc['oov_reduction_count']})")
    print(f"Mean Dynamic Gate Shift:      {ev_soc['mean_gate_before']:.4f} -> {ev_soc['mean_gate_after']:.4f} ({ev_soc['delta_gate']:+.4f})")
    print(f"Shadow Benchmark ROC-AUC:     {ev_ben['roc_auc_after']:.4f} (Zero Regression: {ev_ben['zero_regression_verified']})")
    print(f"Shadow Benchmark FPR@95%TPR:  {ev_ben['fpr_at_95_tpr_after']:.4f}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(main())
