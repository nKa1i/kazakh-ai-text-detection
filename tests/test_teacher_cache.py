# -*- coding: utf-8 -*-
import ast
import os
import subprocess
import sys
import numpy as np
import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.models.teacher_cache import (
    build_oof_teacher_cache,
    load_teacher_cache,
    save_teacher_cache,
    validate_teacher_source_isolation,
)


def _mock_embed_fn(texts):
    rng = np.random.default_rng(42)
    feats = []
    for t in texts:
        is_ai = 1.0 if "жасанды" in t else -1.0
        base = rng.normal(0.0, 0.2, size=768).astype(np.float32)
        base[:16] += is_ai * 1.5
        norm = max(1e-6, float(np.linalg.norm(base)))
        feats.append((base / norm).astype(np.float32))
    return np.vstack(feats) if feats else np.zeros((0, 768), dtype=np.float32)


def test_teacher_source_isolation_rejects_held_out_paths():
    with pytest.raises(ValueError):
        validate_teacher_source_isolation(
            os.path.join(REPO_ROOT, "data", "kazai_bench_v2_test.csv"),
            root_dir=REPO_ROOT,
        )
    with pytest.raises(ValueError):
        validate_teacher_source_isolation(
            os.path.join(REPO_ROOT, "data", "kazai_bench_v2_cross_domain.json"),
            root_dir=REPO_ROOT,
        )
    info = validate_teacher_source_isolation(
        os.path.join(REPO_ROOT, "data", "kazai_bench_v2_train.csv"),
        root_dir=REPO_ROOT,
    )
    assert info["overlap_count"] == 0
    assert info["train_rows"] == 1600


def test_build_save_and_load_oof_teacher_cache(tmp_path):
    train_records = []
    val_records = []
    for i in range(40):
        train_records.append({"id": f"h_{i}", "text": f"Кеше ауылда тамаша кеш өтті {i}.", "label": 0, "domain": "news"})
        train_records.append({"id": f"a_{i}", "text": f"Бұл мәтін жасанды түрде жасалды {i}.", "label": 1, "domain": "news"})
    for i in range(10):
        val_records.append({"id": f"vh_{i}", "text": f"Табиғи адам жазған сөйлем {i}.", "label": 0, "domain": "news"})
        val_records.append({"id": f"va_{i}", "text": f"Осы мәтін жасанды модельден алынды {i}.", "label": 1, "domain": "news"})

    bundle = build_oof_teacher_cache(
        train_records=train_records,
        val_records=val_records,
        embed_fn=_mock_embed_fn,
        n_splits=5,
        seed=42,
    )
    assert bundle["train_features"].shape == (80, 768)
    assert bundle["train_oof_logits"].shape == (80, 2)
    assert bundle["val_features"].shape == (20, 768)
    assert bundle["val_probe_logits"].shape == (20, 2)
    assert bundle["oof_cv_roc_auc"] > 0.90

    npz_path = tmp_path / "cache.npz"
    json_path = tmp_path / "cache.json"
    save_teacher_cache(bundle, str(npz_path), str(json_path))
    assert npz_path.is_file()
    assert json_path.is_file()

    loaded = load_teacher_cache(str(npz_path))
    assert len(loaded["id_to_feature"]) == 80
    assert len(loaded["id_to_oof_logit"]) == 80
    assert loaded["id_to_feature"]["h_0"].shape == (768,)
    assert loaded["id_to_oof_logit"]["h_0"].shape == (2,)


def test_load_teacher_cache_empty_ids(tmp_path):
    bundle = {
        "train_ids": [],
        "train_features": np.zeros((0, 768), dtype=np.float32),
        "train_oof_logits": np.zeros((0, 2), dtype=np.float32),
        "val_ids": [],
        "val_features": np.zeros((0, 768), dtype=np.float32),
        "val_probe_logits": np.zeros((0, 2), dtype=np.float32),
        "teacher_dim": 768,
        "oof_cv_roc_auc": 0.5,
        "oof_cv_accuracy": 0.5,
        "val_probe_roc_auc": 0.5,
    }
    npz_path = tmp_path / "empty_cache.npz"
    json_path = tmp_path / "empty_cache.json"
    save_teacher_cache(bundle, str(npz_path), str(json_path))
    assert npz_path.is_file()

    loaded = load_teacher_cache(str(npz_path))
    assert loaded["id_to_feature"] == {}
    assert loaded["id_to_oof_logit"] == {}
    assert loaded["teacher_dim"] == 768


def test_zero_torch_transformers_top_level_import():
    cache_py = os.path.join(REPO_ROOT, "src", "models", "teacher_cache.py")
    with open(cache_py, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename="teacher_cache.py")
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in ("torch", "transformers"), f"Top-level import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.module not in ("torch", "transformers"), f"Top-level from import: {node.module}"


def test_cli_extract_teacher_cache_help():
    cli_path = os.path.join(REPO_ROOT, "scripts", "extract_teacher_cache.py")
    result = subprocess.run(
        [sys.executable, cli_path, "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.returncode == 0
    assert "--train-csv" in result.stdout
    assert "--model-name" in result.stdout
