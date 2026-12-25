# -*- coding: utf-8 -*-
"""Regression tests for repository hygiene, FST parity, BOM cleanliness, and API import safety."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _tracked_files() -> list[str]:
    out = subprocess.check_output(
        ["git", "ls-files"], cwd=REPO_ROOT, text=True
    )
    return [line.strip() for line in out.splitlines() if line.strip()]


def test_api_fst_analyzer_matches_canonical_root():
    from fst_analyzer import AdvancedKazakhFSTAnalyzer as RootFST
    from api.fst_analyzer import AdvancedKazakhFSTAnalyzer as ApiFST

    assert ApiFST is RootFST

    root_fst = RootFST()
    api_fst = ApiFST()
    samples = [
        "Бұл қызметке ешкім қанағаттанбады және пайдаланбады.",
        "Жаңа жұмысшы мектептерімізден келгенмін.",
        "Каспиден доставкасы өте тез болды.",
    ]
    for text in samples:
        assert api_fst.analyze_and_segment(text) == root_fst.analyze_and_segment(text)

    neg_seg = api_fst.analyze_and_segment("қанағаттанбаған")
    assert "-ба" in neg_seg
    assert "-ған" in neg_seg
    assert "-шы" in api_fst.analyze_and_segment("жұмысшы")


def test_no_utf8_bom_or_syntax_error_in_tracked_python_files():
    bom_files = []
    syntax_errors = []
    for rel in _tracked_files():
        if not rel.endswith(".py") or rel == "tests/test_repo_hygiene_and_parity.py":
            continue
        abs_path = os.path.join(REPO_ROOT, rel)
        raw = open(abs_path, "rb").read()
        if raw.startswith(b"\xef\xbb\xbf"):
            bom_files.append(rel)
            continue
        try:
            ast.parse(raw.decode("utf-8"), filename=rel)
        except SyntaxError as exc:
            syntax_errors.append((rel, str(exc)))

    assert bom_files == [], f"Tracked Python files contain UTF-8 BOM: {bom_files}"
    assert syntax_errors == [], f"Tracked Python files have syntax errors: {syntax_errors}"


def test_no_local_home_paths_or_author_slug_in_tracked_metadata():
    # Match Windows user home paths (e.g. X:\Users\<name>\...) without embedding forbidden literal strings
    win_home_re = re.compile(r"[A-Za-z]:[/\\]{1,2}Users[/\\]{1,2}", re.IGNORECASE)
    hardcoded_drive_re = re.compile(r"D:/roberta/data", re.IGNORECASE)
    extra_forbidden = os.environ.get("FORBIDDEN_AUTHOR_SLUG", "").strip().lower()

    eval_jsons = [
        "data/fever_checkpoint_eval_v2.json",
        "data/fever_kaz_roberta_morpho_eval_v2.json",
        "data/statistical_evaluation_v2.json",
        "data/v2_candidate_evaluation.json",
    ]
    leaks = []
    for rel in eval_jsons:
        txt = open(os.path.join(REPO_ROOT, rel), encoding="utf-8").read()
        if win_home_re.search(txt):
            leaks.append((rel, "local_home_path"))

    for rel in _tracked_files():
        if not rel.endswith(".py") or rel == "tests/test_repo_hygiene_and_parity.py":
            continue
        txt = open(os.path.join(REPO_ROOT, rel), encoding="utf-8").read()
        if win_home_re.search(txt):
            leaks.append((rel, "local_home_path"))
        if hardcoded_drive_re.search(txt):
            leaks.append((rel, "hardcoded_d_drive"))
        if extra_forbidden and extra_forbidden in txt.lower():
            leaks.append((rel, "author_kaggle_slug"))

    assert leaks == [], f"Found path/identity leaks in tracked files: {leaks}"


def test_dual_stream_kaggle_kernel_supports_output_dir_and_clean_slug(tmp_path, monkeypatch):
    from src.models.dual_stream_trainer import generate_dual_stream_kaggle_kernel

    monkeypatch.delenv("KAGGLE_KERNEL_SLUG", raising=False)
    paths = generate_dual_stream_kaggle_kernel(REPO_ROOT, output_dir=str(tmp_path))

    assert os.path.commonpath([str(tmp_path), paths["kernel_py"]]) == str(tmp_path)
    assert os.path.isfile(paths["kernel_py"])
    assert os.path.isfile(paths["metadata_json"])

    meta = json.loads(open(paths["metadata_json"], encoding="utf-8").read())
    assert meta["id"] == "anonymous/kazakh-gpu-runner-nb"
    assert not os.path.exists(
        os.path.join(REPO_ROOT, "kaggle_runner", "kernels", "dual_stream_trainer")
    )


def test_api_model_imports_lazily_without_sys_exit():
    env = os.environ.copy()
    env["MODEL_PATH_PURE"] = os.path.join(REPO_ROOT, "_nonexistent_pure_model")
    env["MODEL_PATH_FST"] = os.path.join(REPO_ROOT, "_nonexistent_fst_model")
    env["PYTHONIOENCODING"] = "utf-8"

    code = (
        "import api.model as m\n"
        "assert hasattr(m, 'predict')\n"
        "try:\n"
        "    m.predict('сәлем')\n"
        "    raise AssertionError('Expected RuntimeError when weights are missing')\n"
        "except RuntimeError:\n"
        "    pass\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"api.model failed lazy import check:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
