# -*- coding: utf-8 -*-
"""
src/bench/human_harvester.py: Harvests, caches, sanitizes, and deduplicates
authentic pre-LLM / human-authored Kazakh texts across 5 functional genres + consumer reviews.
"""

import csv
import json
import os
import re
import sys
import urllib.request
from typing import Any, Dict, List, Set

from src.bench.text_hygiene import (
    deduplicate_records,
    is_valid_kazakh_text,
    strip_emojis_and_control_chars,
)

# Expand CSV field size limit for large text passages in book datasets
csv.field_size_limit(10_000_000)

PUBLIC_HUMAN_SOURCES = {
    "kazqad_part.jsonl": (
        "https://huggingface.co/datasets/issai/LLM_Eval_Using_Kazakh/resolve/main/Datasets/KazQad_part.jsonl",
        1_200_000,
    ),
    "belebele.jsonl": (
        "https://huggingface.co/datasets/issai/LLM_Eval_Using_Kazakh/resolve/main/Datasets/Belebele.jsonl",
        900_000,
    ),
    "reviews_2gis.csv": (
        "https://huggingface.co/datasets/kkenbbi/kazakh_reviews_2gis/resolve/main/Reviews%20-%20Reviews.csv",
        300_000,
    ),
    "leipzig.csv": (
        "https://huggingface.co/datasets/kz-transformers/multidomain-kazakh-dataset/resolve/main/leipzig.csv",
        1_500_000,
    ),
    "oscar.csv": (
        "https://huggingface.co/datasets/kz-transformers/multidomain-kazakh-dataset/resolve/main/oscar.csv",
        1_500_000,
    ),
    "kazakh_books.csv": (
        "https://huggingface.co/datasets/kz-transformers/multidomain-kazakh-dataset/resolve/main/kazakhBooks.csv",
        2_500_000,
    ),
    "mangi_nlp.jsonl": (
        "https://huggingface.co/datasets/mangi-llm/Kazakh_Multi-Task_corpus/resolve/main/kazakh_nlp_dataset.jsonl",
        900_000,
    ),
}

_CASUAL_RE = re.compile(
    r"\b(мен|менің|маған|біз|біздің|сен|сіз|ғой|қой|шығар|қалай|неге|жарайды|рахмет|сәлем)\b",
    re.IGNORECASE | re.UNICODE,
)

_LEGAL_KEYWORDS_RE = re.compile(
    r"\b(заң\w*|кодекс\w*|бап\w*|қаулы\w*|жарлық\w*|министрлік\w*|үкімет\w*|сот\w*|"
    r"құқық\w*|бұйрық\w*|мемлекеттік|бюджет\w*|салық\w*|келісімшарт\w*|регламент\w*|"
    r"әкімшілік|парламент\w*|мәжіліс\w*|сенат\w*|депутат\w*|конституция\w*)\b",
    re.IGNORECASE | re.UNICODE,
)

_ACADEMIC_KEYWORDS_RE = re.compile(
    r"\b(зерттеу\w*|ғылым\w*|теория\w*|методология\w*|морфология\w*|физика\w*|химия\w*|"
    r"биология\w*|математика\w*|тарих\w*|география\w*|энциклопедия\w*|анықтама\w*|"
    r"формула\w*|жүйе\w*|талдау\w*|ғасыр\w*|мемлекет\w*|облыс\w*|аудан\w*)\b",
    re.IGNORECASE | re.UNICODE,
)

_FICTION_KEYWORDS_RE = re.compile(
    r"\b(деді|деп\s+айтты|күбірледі|күрсінді|жымиды|көзіне|жүрегі|сезім|бейне|"
    r"табиғат|аспан|күн\s+батып|жел\s+есіп|анасы|әкесі|балалық|ауылдың\s+шеті|"
    r"қарап\s+тұрып|ойға\s+шомды|толқып|сағыныш)\b",
    re.IGNORECASE | re.UNICODE,
)


def _ensure_cached_file(cache_dir: str, filename: str, url: str, max_bytes: int, offline: bool) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    target_path = os.path.join(cache_dir, filename)
    if os.path.isfile(target_path) and os.path.getsize(target_path) > 100:
        return target_path
    if offline:
        return target_path

    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "KazAIBench/2.0",
                "Range": f"bytes=0-{max_bytes}",
            },
        )
        raw_bytes = urllib.request.urlopen(req, timeout=25).read()
        text_data = raw_bytes.decode("utf-8", errors="ignore")
        # Drop potentially truncated final line from Range byte slice
        lines = text_data.splitlines()
        if len(lines) > 2:
            text_data = "\n".join(lines[:-1]) + "\n"
        with open(target_path, "w", encoding="utf-8") as f:
            f.write(text_data)
    except Exception:
        pass
    return target_path


def _split_into_clean_passages(raw_text: str, min_chars: int = 55, max_chars: int = 450) -> List[str]:
    cleaned = strip_emojis_and_control_chars(raw_text)
    if not cleaned:
        return []
    if min_chars <= len(cleaned) <= max_chars and is_valid_kazakh_text(cleaned, min_chars=min_chars):
        return [cleaned]

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    passages: List[str] = []
    buf: List[str] = []
    cur_len = 0
    for s in sentences:
        if cur_len + len(s) + 1 > max_chars and buf:
            cand = " ".join(buf)
            if is_valid_kazakh_text(cand, min_chars=min_chars):
                passages.append(cand)
            buf = [s]
            cur_len = len(s)
        else:
            buf.append(s)
            cur_len += len(s) + 1
    if buf:
        cand = " ".join(buf)
        if is_valid_kazakh_text(cand, min_chars=min_chars):
            passages.append(cand)
    return passages


def harvest_human_corpora(root_dir: str, offline: bool = False) -> Dict[str, List[Dict[str, Any]]]:
    """
    Harvests and deduplicates authentic human Kazakh texts across:
      - news
      - academic
      - official_legal
      - fiction_literature
      - social_casual
      - consumer_reviews
    """
    cache_dir = os.path.join(root_dir, "data", "raw_corpora_cache")
    for fname, (url, max_b) in PUBLIC_HUMAN_SOURCES.items():
        _ensure_cached_file(cache_dir, fname, url, max_b, offline=offline)

    pools: Dict[str, List[Dict[str, Any]]] = {
        "news": [],
        "academic": [],
        "official_legal": [],
        "fiction_literature": [],
        "social_casual": [],
        "consumer_reviews": [],
    }

    # 1. Local verified human consumer reviews (KazSAnDRA train.csv, test.csv, seed_human_reviews_1k)
    for rel_csv in ("dataset_package/data/train.csv", "dataset_package/data/test.csv"):
        p = os.path.join(root_dir, rel_csv)
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if str(row.get("label", "")).strip() == "0":
                        txt = strip_emojis_and_control_chars(row.get("text", ""))
                        if is_valid_kazakh_text(txt, min_chars=20):
                            pools["consumer_reviews"].append(
                                {
                                    "text": txt,
                                    "label": 0,
                                    "domain": "consumer_reviews",
                                    "generator": "human",
                                    "source": "kazsandra_local",
                                }
                            )

    p_seed = os.path.join(root_dir, "data", "seed_human_reviews_1k.json")
    if os.path.isfile(p_seed):
        try:
            with open(p_seed, "r", encoding="utf-8") as f:
                seed_data = json.load(f)
                for item in seed_data:
                    if int(item.get("label", 0)) == 0:
                        txt = strip_emojis_and_control_chars(item.get("text", ""))
                        if is_valid_kazakh_text(txt, min_chars=20):
                            pools["consumer_reviews"].append(
                                {
                                    "text": txt,
                                    "label": 0,
                                    "domain": "consumer_reviews",
                                    "generator": "human",
                                    "source": "seed_human_reviews_1k",
                                }
                            )
        except Exception:
            pass

    # 2. Public 2GIS Kazakh consumer reviews -> consumer_reviews
    p_2gis = os.path.join(cache_dir, "reviews_2gis.csv")
    if os.path.isfile(p_2gis):
        with open(p_2gis, "r", encoding="utf-8", errors="ignore") as f:
            for row in csv.DictReader(f):
                txt = strip_emojis_and_control_chars(row.get("text", ""))
                if is_valid_kazakh_text(txt, min_chars=20):
                    pools["consumer_reviews"].append(
                        {
                            "text": txt,
                            "label": 0,
                            "domain": "consumer_reviews",
                            "generator": "human",
                            "source": "kkenbbi/kazakh_reviews_2gis",
                        }
                    )

    # 3. Local verified Threads comments (threads_staged & sentinel_inbox) -> social_casual
    for subdir in ("data/threads_staged", "data/sentinel_inbox"):
        dpath = os.path.join(root_dir, subdir)
        if os.path.isdir(dpath):
            for fname in sorted(os.listdir(dpath)):
                if not fname.endswith(".json"):
                    continue
                fpath = os.path.join(dpath, fname)
                try:
                    data = json.load(open(fpath, "r", encoding="utf-8"))
                    items = (
                        data
                        if isinstance(data, list)
                        else data.get("items", data.get("comments", data.get("posts", [])))
                    )
                    for item in items:
                        txt = (
                            (item.get("text_anonymized") or item.get("text") or "")
                            if isinstance(item, dict)
                            else str(item)
                        )
                        txt = strip_emojis_and_control_chars(txt)
                        if is_valid_kazakh_text(txt, min_chars=20):
                            pools["social_casual"].append(
                                {
                                    "text": txt,
                                    "label": 0,
                                    "domain": "social_casual",
                                    "generator": "human",
                                    "source": "meta_threads_verified",
                                }
                            )
                except Exception:
                    continue

    # 4. Local gold encyclopedic corpus & FEVER evidence sentences -> academic
    kc_path = os.path.join(root_dir, "data", "kazakh_knowledge_corpus.jsonl")
    if os.path.isfile(kc_path):
        with open(kc_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                txt = strip_emojis_and_control_chars(obj.get("text") or obj.get("passage") or "")
                if is_valid_kazakh_text(txt, min_chars=50):
                    pools["academic"].append(
                        {
                            "text": txt,
                            "label": 0,
                            "domain": "academic",
                            "generator": "human",
                            "source": "kazakh_wikipedia_gold",
                        }
                    )

    # 5. ISSAI KazQad & Belebele human passages -> academic, fiction_literature, official_legal
    for fname, src_tag in (("kazqad_part.jsonl", "issai/KazQad"), ("belebele.jsonl", "issai/Belebele")):
        fpath = os.path.join(cache_dir, fname)
        if not os.path.isfile(fpath):
            continue
        with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                raw_ctx = obj.get("context") or obj.get("flores_passage") or ""
                for p_txt in _split_into_clean_passages(raw_ctx, min_chars=60, max_chars=420):
                    if _FICTION_KEYWORDS_RE.search(p_txt):
                        target_dom = "fiction_literature"
                    elif _LEGAL_KEYWORDS_RE.search(p_txt):
                        target_dom = "official_legal"
                    else:
                        target_dom = "academic"
                    pools[target_dom].append(
                        {
                            "text": p_txt,
                            "label": 0,
                            "domain": target_dom,
                            "generator": "human",
                            "source": src_tag,
                        }
                    )

    # 6. Mangi-LLM human-curated Kazakh NLP dataset -> sentiment/social, reading/fiction, QA/academic
    mangi_path = os.path.join(cache_dir, "mangi_nlp.jsonl")
    if os.path.isfile(mangi_path):
        with open(mangi_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                task_t = str(obj.get("task_type", ""))
                txt = strip_emojis_and_control_chars(
                    obj.get("text") or obj.get("passage") or obj.get("context") or ""
                )
                if not is_valid_kazakh_text(txt, min_chars=25):
                    continue
                if task_t == "sentiment_analysis":
                    pools["social_casual"].append(
                        {
                            "text": txt,
                            "label": 0,
                            "domain": "social_casual",
                            "generator": "human",
                            "source": "mangi/sentiment",
                        }
                    )
                elif task_t == "reading_comprehension":
                    pools["fiction_literature"].append(
                        {
                            "text": txt,
                            "label": 0,
                            "domain": "fiction_literature",
                            "generator": "human",
                            "source": "mangi/reading",
                        }
                    )
                elif task_t in ("question_answering", "grammar_exercise"):
                    pools["academic"].append(
                        {
                            "text": txt,
                            "label": 0,
                            "domain": "academic",
                            "generator": "human",
                            "source": f"mangi/{task_t}",
                        }
                    )

    # 7. Leipzig, OSCAR, and KazakhBooks pre-LLM corpora -> news, official_legal, fiction_literature, social_casual
    for csv_name, src_label in (
        ("leipzig.csv", "leipzig_pre2022"),
        ("oscar.csv", "oscar_pre2022"),
        ("kazakh_books.csv", "kazakh_books_pre2022"),
    ):
        cpath = os.path.join(cache_dir, csv_name)
        if not os.path.isfile(cpath):
            continue
        with open(cpath, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("predicted_language") not in ("kaz", None, ""):
                    continue
                raw_t = row.get("text", "")
                for p_txt in _split_into_clean_passages(raw_t, min_chars=55, max_chars=380):
                    if csv_name == "kazakh_books.csv" or _FICTION_KEYWORDS_RE.search(p_txt):
                        dom = "fiction_literature"
                    elif _LEGAL_KEYWORDS_RE.search(p_txt):
                        dom = "official_legal"
                    elif _CASUAL_RE.search(p_txt) and len(pools["social_casual"]) < 250:
                        dom = "social_casual"
                    elif _ACADEMIC_KEYWORDS_RE.search(p_txt) and len(pools["academic"]) < 400:
                        dom = "academic"
                    else:
                        dom = "news"
                    pools[dom].append(
                        {
                            "text": p_txt,
                            "label": 0,
                            "domain": dom,
                            "generator": "human",
                            "source": src_label,
                        }
                    )

    # Global SHA-256 deduplication across all human pools so no human text appears in two genres
    global_seen: Set[str] = set()
    # Deduplicate smaller specialized pools first so they retain priority
    priority_order = (
        "consumer_reviews",
        "social_casual",
        "official_legal",
        "fiction_literature",
        "academic",
        "news",
    )
    deduped_pools: Dict[str, List[Dict[str, Any]]] = {}
    for genre in priority_order:
        deduped_pools[genre] = deduplicate_records(pools[genre], seen_hashes=global_seen)

    # Aliases for 6-genre compatibility across different naming conventions
    deduped_pools["news_journalism"] = deduped_pools["news"]
    deduped_pools["academic_educational"] = deduped_pools["academic"]

    return deduped_pools
