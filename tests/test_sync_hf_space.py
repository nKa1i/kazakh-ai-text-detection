# -*- coding: utf-8 -*-
"""Tests for scripts/sync_hf_space.py canonical-to-hf_space parity enforcement."""

from __future__ import annotations

import os
import shutil

from scripts.sync_hf_space import (
    BUNDLE_ONLY_FILES,
    MIRROR_MANIFEST,
    check_parity,
    is_clean,
    main,
    sync_bundle,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_repo_hf_space_parity_is_clean():
    report = check_parity(REPO_ROOT)
    assert is_clean(report), f"hf_space parity drift detected: {report}"
    assert main(["--check", "--repo-root", REPO_ROOT]) == 0


def test_sync_detects_and_repairs_drift_in_isolated_tree(tmp_path):
    # Stage minimal copy of all manifest sources and bundle-only files in tmp_path
    for rel in BUNDLE_ONLY_FILES:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(os.path.join(REPO_ROOT, rel), dst)

    for src_rel, dst_rel in MIRROR_MANIFEST:
        src_copy = tmp_path / src_rel
        dst_copy = tmp_path / dst_rel
        src_copy.parent.mkdir(parents=True, exist_ok=True)
        dst_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(os.path.join(REPO_ROOT, src_rel), src_copy)
        shutil.copy2(os.path.join(REPO_ROOT, dst_rel), dst_copy)

    assert main(["--check", "--repo-root", str(tmp_path)]) == 0

    # Introduce drift in a mirrored file
    mutated = tmp_path / "hf_space/fst_analyzer.py"
    mutated.write_text("# drifted copy\n", encoding="utf-8")

    drifted_report = check_parity(str(tmp_path))
    assert not is_clean(drifted_report)
    assert any("fst_analyzer.py" in item for item in drifted_report["drifted"])
    assert main(["--check", "--repo-root", str(tmp_path)]) == 1

    # Repair drift via sync_bundle
    updated = sync_bundle(str(tmp_path))
    assert ("fst_analyzer.py", "hf_space/fst_analyzer.py") in updated
    assert main(["--check", "--repo-root", str(tmp_path)]) == 0
