# -*- coding: utf-8 -*-
"""
scripts/extract_teacher_cache.py: CLI wrapper for extracting offline KazRoBERTa
features and unbiased 5-fold OOF logits strictly from data/kazai_bench_v2_train.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.models.dual_stream_trainer import stratified_train_val_split
from src.models.teacher_cache import (
    DEFAULT_TEACHER_MODEL,
    build_oof_teacher_cache,
    extract_kazroberta_embeddings,
    save_teacher_cache,
    validate_teacher_source_isolation,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract offline KazRoBERTa feature/OOF logit cache on train CSV only.")
    parser.add_argument("--train-csv", type=str, default=os.path.join(REPO_ROOT, "data", "kazai_bench_v2_train.csv"))
    parser.add_argument("--model-name", type=str, default=DEFAULT_TEACHER_MODEL)
    parser.add_argument("--out-npz", type=str, default=os.path.join(REPO_ROOT, "data", "teacher_kazroberta_cache_v2.npz"))
    parser.add_argument("--out-json", type=str, default=os.path.join(REPO_ROOT, "data", "teacher_kazroberta_cache_v2.json"))
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    iso = validate_teacher_source_isolation(args.train_csv, REPO_ROOT)
    with open(args.train_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    train_sub, val_sub = stratified_train_val_split(rows, val_ratio=0.10, seed=args.seed)

    def _embed(texts):
        return extract_kazroberta_embeddings(
            texts,
            model_name=args.model_name,
            batch_size=args.batch_size,
            max_length=args.max_length,
        )

    bundle = build_oof_teacher_cache(train_sub, val_sub, embed_fn=_embed, n_splits=5, seed=args.seed)
    save_teacher_cache(bundle, args.out_npz, args.out_json)
    print(json.dumps({
        "isolation": iso,
        "oof_cv_roc_auc": bundle["oof_cv_roc_auc"],
        "oof_cv_accuracy": bundle["oof_cv_accuracy"],
        "val_probe_roc_auc": bundle["val_probe_roc_auc"],
        "out_npz": args.out_npz,
    }, indent=2))


if __name__ == "__main__":
    main()
