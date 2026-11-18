# -*- coding: utf-8 -*-
import csv
import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.bench.formal_augmentation import build_formal_legal_augmentation_pool
from src.bench.leakage_gate import validate_benchmark_split, verify_split_isolation
from src.models.dual_stream_trainer import stratified_train_val_split


def test_formal_augmentation_zero_leakage_and_length_balance():
    train_path = os.path.join(REPO_ROOT, "data", "kazai_bench_v2_train.csv")
    test_path = os.path.join(REPO_ROOT, "data", "kazai_bench_v2_test.csv")
    cd_path = os.path.join(REPO_ROOT, "data", "kazai_bench_v2_cross_domain.json")

    with open(train_path, "r", encoding="utf-8") as f:
        train_rows = list(csv.DictReader(f))
    with open(test_path, "r", encoding="utf-8") as f:
        test_rows = list(csv.DictReader(f))
    with open(cd_path, "r", encoding="utf-8") as f:
        cd_rows = json.load(f)

    train_sub, val_sub = stratified_train_val_split(train_rows, val_ratio=0.10, seed=42)
    bundle = build_formal_legal_augmentation_pool(
        REPO_ROOT,
        train_sub_records=train_sub,
        val_sub_records=val_sub,
        target_val_formal_hard=80,
        max_train_aug_pairs=180,
        seed=42,
    )

    train_aug = bundle["train_aug"]
    val_hard = bundle["val_formal_hard"]
    stats = bundle["stats"]

    assert len(train_aug) >= 120
    assert len(val_hard) >= 60
    assert stats["train_val_parent_overlap"] == 0

    # Strict cryptographic isolation from held-out test, cross-domain, val_sub, and train_sub
    for split in (train_aug, val_hard):
        assert verify_split_isolation(split, test_rows)["overlap_count"] == 0
        assert verify_split_isolation(split, cd_rows)["overlap_count"] == 0
        assert verify_split_isolation(split, val_sub)["overlap_count"] == 0
        assert verify_split_isolation(split, train_sub)["overlap_count"] == 0
        v_check = validate_benchmark_split(split)
        assert v_check["passed"] is True, f"Split quality validation failed: {v_check}"

    assert verify_split_isolation(train_aug, val_hard)["overlap_count"] == 0

    # Length-debiasing check on combined official_legal training subset & val_formal_hard
    comb = stats["combined_train_official_legal_med_words"]
    assert abs(comb["human_n"] - comb["ai_n"]) <= 2
    assert abs(comb["human_med"] - comb["ai_med"]) <= 12

    vh = stats["val_formal_hard_med_words"]
    assert vh["human_n"] == vh["ai_n"]
    assert abs(vh["human_med"] - vh["ai_med"]) <= 12
