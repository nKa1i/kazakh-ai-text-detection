# -*- coding: utf-8 -*-
"""Tests for Sub-Project 2: KazAI-Bench v2 Construction & Anti-Circularity Gate."""

import os
import sys
import unicodedata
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


def test_deduplicate_and_isolation_handle_none_and_missing_text():
    records_with_none = [
        {"text": None, "label": 0},
        {"label": 0},
        {"text": "   ", "label": 1},
        {"text": "Алматы қаласында жаңа мектеп ашылды.", "label": 0},
    ]
    deduped = deduplicate_records(records_with_none)
    assert len(deduped) == 1
    assert deduped[0]["text"] == "Алматы қаласында жаңа мектеп ашылды."

    split_a = [{"text": None}, {}]
    split_b = [{"text": None}]
    iso = verify_split_isolation(split_a, split_b)
    assert iso["split_a_unique_hashes"] == 0
    assert iso["split_b_unique_hashes"] == 0
    assert iso["overlap_count"] == 0
    assert iso["is_isolated"] is True


def test_compute_normalized_sha256_unifies_nfd_and_nfc():
    text_nfc = "Қазақстанның жүйесі мен білімі."
    text_nfd = unicodedata.normalize("NFD", text_nfc)
    assert text_nfc != text_nfd
    assert compute_normalized_sha256(text_nfc) == compute_normalized_sha256(text_nfd)


def test_validate_benchmark_split_rejects_empty_or_invalid_records():
    res_empty_text = validate_benchmark_split([{"text": "", "label": 0}])
    assert res_empty_text["passed"] is False

    res_none_text = validate_benchmark_split([{"text": None, "label": 0}])
    assert res_none_text["passed"] is False

    res_empty_list = validate_benchmark_split([])
    assert res_empty_list["passed"] is False


from models.heuristic_detector import OfflineHeuristicDetector
from src.bench.human_harvester import harvest_human_corpora
from src.bench.multi_llm_builder import (
    assemble_non_template_ai_pool,
    build_neutral_genre_prompt,
    generate_kaggle_t4_kernel_files,
)


def test_build_neutral_genre_prompt_contains_zero_heuristic_markers():
    for genre in (
        "news",
        "academic",
        "official_legal",
        "fiction_literature",
        "social_casual",
        "news_journalism",
        "academic_educational",
    ):
        prompt_obj = build_neutral_genre_prompt(
            genre=genre,
            topic_seed="Білім беру және цифрлық технологиялар",
            target_words=65,
            generator_id="Qwen/Qwen2.5-7B-Instruct",
        )
        prompt_text = prompt_obj["prompt"]
        for marker_regex in (
            OfflineHeuristicDetector.AI_MARKERS
            + OfflineHeuristicDetector.CALQUE_AND_INVARIANT_AI_PATTERNS
        ):
            raw_phrase = marker_regex.replace(r"\b", "").replace(r"\w*", "")
            assert raw_phrase not in prompt_text.lower()


def test_human_harvester_builds_disjoint_authentic_pools():
    human_pools = harvest_human_corpora(REPO_ROOT, offline=False)
    target_genres = [
        "news",
        "academic",
        "official_legal",
        "fiction_literature",
        "social_casual",
        "consumer_reviews",
        "news_journalism",
        "academic_educational",
    ]
    for genre in target_genres:
        assert genre in human_pools, f"Genre {genre} missing from human pools"
        assert len(human_pools[genre]) >= 60, (
            f"Insufficient human samples for {genre}: {len(human_pools[genre])}"
        )
        for item in human_pools[genre]:
            assert item["label"] == 0
            assert is_valid_kazakh_text(item["text"], min_chars=20)

    # Disjointness check across core 6 genres: verify no cross-genre duplicate text hashes
    core_genres = ["news", "academic", "official_legal", "fiction_literature", "social_casual", "consumer_reviews"]
    seen_hashes = {}
    for genre in core_genres:
        for item in human_pools[genre]:
            h = compute_normalized_sha256(item["text"])
            assert h not in seen_hashes, (
                f"Overlap detected between genre {genre} and {seen_hashes[h]}"
            )
            seen_hashes[h] = genre


def test_multi_llm_builder_prompts_and_kaggle_kernel_generation(tmp_path):
    # 1. Prompt builder marker-free invariant
    for genre in (
        "news",
        "academic",
        "official_legal",
        "fiction_literature",
        "social_casual",
        "news_journalism",
        "academic_educational",
    ):
        prompt_obj = build_neutral_genre_prompt(
            genre=genre,
            topic_seed="Білім беру және цифрлық технологиялар",
            target_words=65,
            generator_id="Qwen/Qwen2.5-7B-Instruct",
        )
        prompt_text = prompt_obj["prompt"]
        for marker_regex in (
            OfflineHeuristicDetector.AI_MARKERS
            + OfflineHeuristicDetector.CALQUE_AND_INVARIANT_AI_PATTERNS
        ):
            raw_phrase = marker_regex.replace(r"\b", "").replace(r"\w*", "")
            assert raw_phrase not in prompt_text.lower()

    # 2. AI pool assembly: >= 60 per genre, zero marker leakage, unique 4-grams
    ai_pools = assemble_non_template_ai_pool(REPO_ROOT, offline=False)
    target_genres = [
        "news",
        "academic",
        "official_legal",
        "fiction_literature",
        "social_casual",
        "consumer_reviews",
        "news_journalism",
        "academic_educational",
    ]
    for genre in target_genres:
        assert genre in ai_pools, f"Genre {genre} missing from AI pools"
        assert len(ai_pools[genre]) >= 60, (
            f"Insufficient AI samples for {genre}: {len(ai_pools[genre])}"
        )
        for item in ai_pools[genre]:
            assert item["label"] == 1
            assert is_valid_kazakh_text(item["text"], min_chars=20)

    # Validate split hygiene on core genres
    core_ai_records = []
    for g in ["news", "academic", "official_legal", "fiction_literature", "social_casual", "consumer_reviews"]:
        core_ai_records.extend(ai_pools[g][:60])
    gate_res = validate_benchmark_split(core_ai_records)
    assert gate_res["ai_text_ai_marker_hit_rate"] < 0.25
    assert gate_res["unique_4gram_ratio"] >= 0.65

    # 3. Kaggle kernel generation
    paths = generate_kaggle_t4_kernel_files(str(tmp_path))
    assert os.path.isfile(paths["kernel_py"])
    assert os.path.isfile(paths["kernel_metadata_json"])
    code = open(paths["kernel_py"], "r", encoding="utf-8").read()
    assert "Qwen/Qwen2.5-7B-Instruct" in code
    assert "google/gemma-2-9b-it" in code
    assert "meta-llama/Llama-3.1-8B-Instruct" in code
    assert "inceptionai/Llama-3.1-Sherkala-8B-Chat" in code

