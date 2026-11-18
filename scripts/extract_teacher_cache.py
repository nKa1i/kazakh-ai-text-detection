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
    load_teacher_cache,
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
    parser.add_argument("--include-formal-aug", action="store_true")
    parser.add_argument("--aug-pairs", type=int, default=180)
    parser.add_argument("--val-formal-hard", type=int, default=80)
    parser.add_argument("--formal-ai-domains", type=str, default="")
    parser.add_argument("--exclude-length-stylometrics", action="store_true")
    parser.add_argument("--reuse-cache-npz", type=str, default="")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    iso = validate_teacher_source_isolation(args.train_csv, REPO_ROOT)
    with open(args.train_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    train_sub, val_sub = stratified_train_val_split(rows, val_ratio=0.10, seed=args.seed)

    train_records = list(train_sub)
    val_records = list(val_sub)
    aug_stats = None
    if args.include_formal_aug:
        from src.bench.formal_augmentation import build_formal_legal_augmentation_pool

        allowed_ai_doms = [s.strip() for s in args.formal_ai_domains.split(",") if s.strip()] or None
        aug_bundle = build_formal_legal_augmentation_pool(
            REPO_ROOT,
            train_sub_records=train_sub,
            val_sub_records=val_sub,
            target_val_formal_hard=args.val_formal_hard,
            max_train_aug_pairs=args.aug_pairs,
            seed=args.seed,
            allowed_train_ai_domains=allowed_ai_doms,
        )
        train_records.extend(aug_bundle["train_aug"])
        val_records.extend(aug_bundle["val_formal_hard"])
        aug_stats = aug_bundle["stats"]

    cached_text_to_vec = {}
    if args.reuse_cache_npz and os.path.isfile(args.reuse_cache_npz):
        prior = load_teacher_cache(args.reuse_cache_npz)
        prior_feats = prior.get("id_to_feature", {})
        for rec in list(train_records) + list(val_records):
            rid = str(rec.get("id", ""))
            txt = str(rec.get("text", ""))
            if rid in prior_feats:
                cached_text_to_vec[txt] = prior_feats[rid]

    def _embed(texts):
        import numpy as np

        if not cached_text_to_vec:
            return extract_kazroberta_embeddings(
                texts,
                model_name=args.model_name,
                batch_size=args.batch_size,
                max_length=args.max_length,
            )
        missing_idx = [i for i, t in enumerate(texts) if t not in cached_text_to_vec]
        if not missing_idx:
            return np.vstack([cached_text_to_vec[t] for t in texts]).astype(np.float32)
        missing_texts = [texts[i] for i in missing_idx]
        new_vecs = extract_kazroberta_embeddings(
            missing_texts,
            model_name=args.model_name,
            batch_size=args.batch_size,
            max_length=args.max_length,
        )
        for idx, vec in zip(missing_idx, new_vecs):
            cached_text_to_vec[texts[idx]] = vec
        return np.vstack([cached_text_to_vec[t] for t in texts]).astype(np.float32)

    bundle = build_oof_teacher_cache(
        train_records,
        val_records,
        embed_fn=_embed,
        n_splits=5,
        seed=args.seed,
        exclude_length_stylometrics=args.exclude_length_stylometrics,
    )
    save_teacher_cache(bundle, args.out_npz, args.out_json)
    print(json.dumps({
        "isolation": iso,
        "train_cache_count": len(train_records),
        "val_cache_count": len(val_records),
        "formal_aug_stats": aug_stats,
        "oof_cv_roc_auc": bundle["oof_cv_roc_auc"],
        "oof_cv_accuracy": bundle["oof_cv_accuracy"],
        "val_probe_roc_auc": bundle["val_probe_roc_auc"],
        "out_npz": args.out_npz,
    }, indent=2))


if __name__ == "__main__":
    main()
