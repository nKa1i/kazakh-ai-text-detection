# -*- coding: utf-8 -*-
import importlib.util
import os
import sys
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.auto_fst.overlay import DynamicFSTOverlay
from models.stylometric_features import (
    STYLOMETRIC_FEATURE_DIM,
    STYLOMETRIC_FEATURE_NAMES,
    extract_stylometric_matrix,
    fit_stylometric_scaler,
)


def test_stylometric_features_shape_determinism_and_fst_sensitivity():
    assert STYLOMETRIC_FEATURE_DIM == 24
    assert len(STYLOMETRIC_FEATURE_NAMES) == 24

    texts = [
        "Бүгінгі таңда цифрлық экономика мемлекеттік басқару тиімділігін арттыруға мүмкіндік береді.",
        "Кеше достарыммен тауға шығып, таза ауада серуендеп, шай ішіп қайттық!",
        "",
    ]
    mean, std = fit_stylometric_scaler(texts[:2])
    assert len(mean) == 24
    assert len(std) == 24
    assert all(s >= 1e-4 for s in std)

    mat1 = extract_stylometric_matrix(texts, mean=mean, std=std)
    mat2 = extract_stylometric_matrix(texts, mean=mean, std=std)
    assert mat1.shape == (3, 24)
    assert mat1.dtype == np.float32
    assert np.all(np.isfinite(mat1))
    assert np.allclose(mat1, mat2)

    # Verify live FST overlay changes loanword/FST features without code change
    sample = ["Достармен кринжден шаршадық, нағыз вайбтадық."]
    ov_before = DynamicFSTOverlay(auto_load_discovered=False)
    ov_after = DynamicFSTOverlay(auto_load_discovered=False)
    ov_after.register_root("кринж", {"harmony": "hard", "coda": "voiced", "origin": "threads_sentinel"})
    ov_after.register_root("вайб", {"harmony": "hard", "coda": "voiced", "origin": "threads_sentinel"})
    m_before = extract_stylometric_matrix(sample, fst_overlay=ov_before)
    m_after = extract_stylometric_matrix(sample, fst_overlay=ov_after)
    assert not np.allclose(m_before, m_after)


def test_hf_space_stylometric_features_byte_parity_and_standalone_import():
    root_f = os.path.join(REPO_ROOT, "models", "stylometric_features.py")
    hf_dir = os.path.join(REPO_ROOT, "hf_space")
    hf_f = os.path.join(hf_dir, "models", "stylometric_features.py")
    assert os.path.isfile(hf_f)
    with open(root_f, "rb") as f1, open(hf_f, "rb") as f2:
        assert f1.read() == f2.read()

    old_path = list(sys.path)
    try:
        sys.path.insert(0, hf_dir)
        spec = importlib.util.spec_from_file_location("hf_stylometric_features", hf_f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        out = mod.extract_stylometric_matrix(["Қазақша сынақ мәтіні."])
        assert out.shape == (1, 24)
    finally:
        sys.path = old_path
