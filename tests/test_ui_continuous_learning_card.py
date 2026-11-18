# -*- coding: utf-8 -*-
"""Tests for Gradio Continuous Learning Telemetry Card and HF Space synchronization."""

import json
from pathlib import Path

from ui.highlighting import render_continuous_learning_card
from ui.app import load_continuous_learning_telemetry, reload_ui_discovered_lexicon


def test_render_continuous_learning_card_renders_metrics_and_escapes_xss():
    """Verify card displays promoted roots, OOV reduction, gate shift, and escapes malicious input."""
    eval_data = {
        "social_corpus_delta": {
            "comments_evaluated": 29,
            "oov_before": 360,
            "oov_after": 332,
            "oov_reduction_count": 28,
            "oov_reduction_pct": 7.78,
            "mean_gate_before": 0.6180,
            "mean_gate_after": 0.5991,
            "gate_shift_delta": -0.0189,
            "human_fpr_after": 0.0,
        },
        "benchmark_guard": {
            "aggregate_roc_auc_after": 1.0,
            "aggregate_fpr_at_95_tpr_after": 0.0,
            "passed": True,
        },
    }
    lexicon_data = {
        "roots": {
            "билет": {"harmony": "soft", "coda": "voiceless"},
            "<script>alert(1)</script>": {"harmony": "hard", "coda": "voiced"},
        }
    }

    html_en = render_continuous_learning_card(eval_data=eval_data, lexicon_data=lexicon_data, lang="en")
    assert "continuous-learning-card" in html_en
    assert "360" in html_en and "332" in html_en
    assert "7.78%" in html_en
    assert "-0.0189" in html_en
    assert "билет" in html_en
    assert "<script>" not in html_en
    assert "&lt;script&gt;" in html_en

    html_kz = render_continuous_learning_card(eval_data=eval_data, lexicon_data=lexicon_data, lang="kz")
    assert "Үздіксіз Оқыту" in html_kz or "Динамикалық FST" in html_kz


def test_ui_telemetry_loader_and_hf_space_sync():
    """Verify UI telemetry helper defaults to v2 artifacts, supports v1 fallback, and hf_space data is synced."""
    card_html = load_continuous_learning_telemetry(lang="en")
    assert "continuous-learning-card" in card_html
    assert "адрес" in card_html
    assert "2067" in card_html
    assert "2017" in card_html
    assert "FPR@95%TPR = 0.4760" in card_html

    v1_html = load_continuous_learning_telemetry(lang="en", prefer_v2=False)
    assert "continuous-learning-card" in v1_html
    assert "билет" in v1_html

    reloaded_html = reload_ui_discovered_lexicon(lang="en")
    assert "continuous-learning-card" in reloaded_html
    assert "адрес" in reloaded_html

    root_dir = Path(__file__).resolve().parent.parent
    for rel in ("discovered_lexicon_v2.json", "continuous_learning_eval_v2.json"):
        src_file = root_dir / "data" / rel
        hf_file = root_dir / "hf_space" / "data" / rel
        assert src_file.is_file(), f"Missing {src_file}"
        assert hf_file.is_file(), f"Missing {hf_file}"
        assert src_file.read_bytes() == hf_file.read_bytes(), f"Mismatch for {rel}"

    v2_lex = json.loads((root_dir / "hf_space" / "data" / "discovered_lexicon_v2.json").read_text(encoding="utf-8"))
    assert "адрес" in v2_lex.get("roots", {})

    hf_lex_v1 = root_dir / "hf_space" / "data" / "discovered_lexicon.json"
    hf_eval_v1 = root_dir / "hf_space" / "data" / "continuous_learning_eval.json"
    assert hf_lex_v1.is_file()
    assert hf_eval_v1.is_file()
    v1_lex = json.loads(hf_lex_v1.read_text(encoding="utf-8"))
    assert "билет" in v1_lex.get("roots", {})
