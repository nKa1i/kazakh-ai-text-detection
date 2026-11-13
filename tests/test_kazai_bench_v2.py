# -*- coding: utf-8 -*-
"""Tests for Sub-Project 2: KazAI-Bench v2 Construction & Anti-Circularity Gate."""

import os
import sys
import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.bench.text_hygiene import (
    compute_normalized_sha256,
    deduplicate_records,
    is_valid_kazakh_text,
    strip_emojis_and_control_chars,
)
from src.bench.leakage_gate import (
    validate_benchmark_split,
    verify_split_isolation,
)


def test_strip_emojis_and_control_chars_removes_all_decorative_emojis():
    dirty = "Жақсы қолданба 👍🏼, 2016-дан бері қолданып жүрмін! 🚀✨😊"
    clean = strip_emojis_and_control_chars(dirty)
    assert "👍" not in clean
    assert "🚀" not in clean
    assert "✨" not in clean
    assert "😊" not in clean
    assert "Жақсы қолданба" in clean
    assert "қолданып жүрмін!" in clean


def test_is_valid_kazakh_text_filters_russian_and_non_cyrillic():
    kaz_text = "Қазақстанның білім беру жүйесінде жаңа технологиялар кеңінен қолданылады."
    rus_only = "В монографии рассмотрены теоретические основы проектирования механизмов."
    cjk_leak = "Бұл жақсы жазба #учебный压力山大啊，期末考试又要来了。"

    assert is_valid_kazakh_text(kaz_text, min_chars=30) is True
    assert is_valid_kazakh_text(rus_only, min_chars=30) is False
    assert is_valid_kazakh_text(cjk_leak, min_chars=20) is False
    assert is_valid_kazakh_text("Қысқа", min_chars=30) is False


def test_deduplicate_records_and_verify_split_isolation():
    records = [
        {"text": "Алматы қаласында жаңа мектеп ашылды.", "label": 0},
        {"text": "  алматы   қаласында жаңа мектеп ашылды. ", "label": 0},
        {"text": "Астанада халықаралық көрме өз жұмысын бастады.", "label": 1},
    ]
    deduped = deduplicate_records(records)
    assert len(deduped) == 2

    split_b = [
        {"text": "Шымкентте жастар форумы жоғары деңгейде өтті.", "label": 0},
    ]
    iso_clean = verify_split_isolation(deduped, split_b)
    assert iso_clean["is_isolated"] is True
    assert iso_clean["overlap_count"] == 0

    split_contaminated = [
        {"text": "Алматы қаласында жаңа мектеп ашылды.", "label": 0},
    ]
    iso_bad = verify_split_isolation(deduped, split_contaminated)
    assert iso_bad["is_isolated"] is False
    assert iso_bad["overlap_count"] == 1


def test_validate_benchmark_split_rejects_circular_template_data():
    circular_records = [
        {
            "text": f"Бүгінгі таңда жүйелі түрде маңызды рөл атқарады мысал {i}.",
            "label": 1,
        }
        for i in range(20)
    ] + [
        {
            "text": f"Кеше ауылға барып қайттық, ауа райы тамаша болды серуен {i}.",
            "label": 0,
        }
        for i in range(20)
    ]
    res = validate_benchmark_split(circular_records)
    assert res["passed"] is False
    assert res["ai_text_ai_marker_hit_rate"] == 1.0
