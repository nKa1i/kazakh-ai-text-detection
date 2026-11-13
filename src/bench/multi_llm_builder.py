# -*- coding: utf-8 -*-
"""
src/bench/multi_llm_builder.py: Harvests non-template LLM generations, constructs
neutral marker-free multi-LLM prompts across 5 functional genres, and generates
the Kaggle T4 4-bit multi-LLM generation kernel.
"""

import json
import os
import re
import urllib.request
from typing import Any, Dict, List, Set

from models.heuristic_detector import OfflineHeuristicDetector
from src.bench.text_hygiene import (
    deduplicate_records,
    is_valid_kazakh_text,
    strip_emojis_and_control_chars,
)

PUBLIC_LLM_SOURCES = {
    "news_sum_adapted.jsonl": (
        "https://huggingface.co/datasets/shayekh/kazakh-news-summarization-20k-adapted/resolve/main/data/train_0.jsonl",
        2_500_000,
    ),
    "kaz_instructions.json": (
        "https://huggingface.co/datasets/AmanMussa/kazakh-instruction-v2/resolve/main/kaz_instructions.json",
        3_000_000,
    ),
}

KAGGLE_OPEN_GENERATORS = (
    "Qwen/Qwen2.5-7B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
    "google/gemma-2-9b-it",
    "inceptionai/Llama-3.1-Sherkala-8B-Chat",
)

GENRE_DESCRIPTIONS_KK = {
    "news": "ақпараттық жаңалық хабарламасы",
    "academic": "ғылыми-танымдық немесе энциклопедиялық үзінді",
    "official_legal": "ресми-іскери немесе құқықтық құжат үзіндісі",
    "fiction_literature": "көркем әдеби баяндау немесе прозалық үзінді",
    "social_casual": "әлеуметтік желідегі еркін пікір немесе жазба",
    "consumer_reviews": "тұтынушының тауар немесе қызмет туралы пікірі",
    "news_journalism": "ақпараттық жаңалық хабарламасы",
    "academic_educational": "ғылыми-танымдық немесе энциклопедиялық үзінді",
}

_LEGAL_AI_RE = re.compile(
    r"\b(заң\w*|кодекс\w*|бап\w*|сот\w*|құқық\w*|министрлік\w*|үкімет\w*|"
    r"мемлекеттік|бюджет\w*|салық\w*|әкімшілік|қаулы\w*|ереже\w*)\b",
    re.IGNORECASE | re.UNICODE,
)

_FICTION_AI_RE = re.compile(
    r"\b(әңгіме\w*|сипатта\w*|кейіпкер\w*|ертегі\w*|өлең\w*|шығарма\w*|роман\w*|"
    r"жазушы\w*|көркем\w*|повесть\w*|аңыз\w*|сахна\w*|сезім\w*|диалог\w*)\b",
    re.IGNORECASE | re.UNICODE,
)

_ACADEMIC_AI_RE = re.compile(
    r"\b(ғылым\w*|теория\w*|зерттеу\w*|физика\w*|химия\w*|биология\w*|"
    r"математика\w*|тарих\w*|алгоритм\w*|модель\w*|энергия\w*|планета\w*)\b",
    re.IGNORECASE | re.UNICODE,
)


def build_neutral_genre_prompt(
    genre: str,
    topic_seed: str,
    target_words: int = 60,
    generator_id: str = "Qwen/Qwen2.5-7B-Instruct",
) -> Dict[str, Any]:
    """
    Constructs a strictly neutral Kazakh generation prompt for open LLMs without
    referencing any phrase from `OfflineHeuristicDetector.AI_MARKERS`.
    """
    genre_desc = GENRE_DESCRIPTIONS_KK.get(genre, GENRE_DESCRIPTIONS_KK["news"])
    clean_topic = strip_emojis_and_control_chars(topic_seed)[:120]
    prompt = (
        f"Тақырып: «{clean_topic}».\n"
        f"Жанр: {genre_desc}.\n"
        f"Тапсырма: Осы тақырып бойынша қазақ тілінде шамамен {target_words} сөзден "
        f"тұратын тұтас мәтін жазыңыз."
    )
    return {
        "genre": genre,
        "topic_seed": clean_topic,
        "target_words": target_words,
        "generator_id": generator_id,
        "prompt": prompt,
    }


def _cache_llm_source(cache_dir: str, filename: str, url: str, max_bytes: int, offline: bool) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    target = os.path.join(cache_dir, filename)
    if os.path.isfile(target) and os.path.getsize(target) > 100:
        return target
    if offline:
        return target
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "KazAIBench/2.0", "Range": f"bytes=0-{max_bytes}"},
        )
        raw = urllib.request.urlopen(req, timeout=25).read().decode("utf-8", errors="ignore")
        with open(target, "w", encoding="utf-8") as f:
            f.write(raw)
    except Exception:
        pass
    return target


def assemble_non_template_ai_pool(root_dir: str, offline: bool = False) -> Dict[str, List[Dict[str, Any]]]:
    """
    Assembles 100% unique, non-template machine-generated Kazakh texts across:
      - news
      - academic
      - official_legal
      - fiction_literature
      - social_casual
      - consumer_reviews
    """
    cache_dir = os.path.join(root_dir, "data", "raw_corpora_cache")
    for fname, (url, max_b) in PUBLIC_LLM_SOURCES.items():
        _cache_llm_source(cache_dir, fname, url, max_b, offline=offline)

    ai_patterns = [
        re.compile(pat, re.IGNORECASE | re.UNICODE)
        for pat in (
            OfflineHeuristicDetector.AI_MARKERS
            + OfflineHeuristicDetector.CALQUE_AND_INVARIANT_AI_PATTERNS
        )
    ]

    pools: Dict[str, List[Dict[str, Any]]] = {
        "news": [],
        "academic": [],
        "official_legal": [],
        "fiction_literature": [],
        "social_casual": [],
        "consumer_reviews": [],
    }

    # 1. Local GPU-verified Qwen-2.5-7B consumer reviews (`data/kazakh_aigc_paired_2k.json`)
    paired_path = os.path.join(root_dir, "data", "kazakh_aigc_paired_2k.json")
    if os.path.isfile(paired_path):
        with open(paired_path, "r", encoding="utf-8") as f:
            for item in json.load(f):
                if int(item.get("label", 0)) == 1:
                    txt = strip_emojis_and_control_chars(item.get("text", ""))
                    if is_valid_kazakh_text(txt, min_chars=25):
                        pools["consumer_reviews"].append(
                            {
                                "text": txt,
                                "label": 1,
                                "domain": "consumer_reviews",
                                "generator": "Qwen-2.5-7B-Instruct",
                                "source": "kazakh_aigc_paired_2k_gpu",
                            }
                        )

    # 2. Local GPU-verified social media generations (`data/kazakh_social_media_ai_1k.jsonl`)
    soc_path = os.path.join(root_dir, "data", "kazakh_social_media_ai_1k.jsonl")
    if os.path.isfile(soc_path):
        with open(soc_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                txt = strip_emojis_and_control_chars(obj.get("text", ""))
                if is_valid_kazakh_text(txt, min_chars=30):
                    pools["social_casual"].append(
                        {
                            "text": txt,
                            "label": 1,
                            "domain": "social_casual",
                            "generator": "Qwen-2.5-7B-Instruct",
                            "source": "kazakh_social_media_ai_1k_gpu",
                        }
                    )

    # 3. LLM-remastered Kazakh news/legal summaries (`news_sum_adapted.jsonl`)
    ns_path = os.path.join(cache_dir, "news_sum_adapted.jsonl")
    if os.path.isfile(ns_path):
        with open(ns_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line.startswith("{") or not line.endswith("}"):
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                summary = strip_emojis_and_control_chars(obj.get("summary", ""))
                if not is_valid_kazakh_text(summary, min_chars=45):
                    continue
                if any(p.search(summary) for p in ai_patterns):
                    continue
                if _LEGAL_AI_RE.search(summary):
                    dom = "official_legal"
                else:
                    dom = "news"
                pools[dom].append(
                    {
                        "text": summary,
                        "label": 1,
                        "domain": dom,
                        "generator": "Adaption-LLM-Kazakh",
                        "source": "shayekh/kazakh-news-summarization-20k-adapted",
                    }
                )

    # 4. Instruction-tuned Kazakh LLM outputs (`kaz_instructions.json`)
    inst_path = os.path.join(cache_dir, "kaz_instructions.json")
    if os.path.isfile(inst_path):
        raw_inst = open(inst_path, "r", encoding="utf-8", errors="ignore").read()
        items: List[Dict[str, Any]] = []
        last_brace = raw_inst.rfind("}")
        if last_brace != -1:
            try:
                candidate = raw_inst[: last_brace + 1].strip()
                if not candidate.endswith("]"):
                    candidate += "]"
                items = json.loads(candidate)
            except Exception:
                items = []

        if not items:
            for match in re.finditer(r"\{[^{}]+\}", raw_inst):
                try:
                    items.append(json.loads(match.group(0)))
                except json.JSONDecodeError:
                    continue

        for obj in items:
            out_txt = strip_emojis_and_control_chars(obj.get("output", ""))
            inst_txt = strip_emojis_and_control_chars(obj.get("instruction", ""))
            if not is_valid_kazakh_text(out_txt, min_chars=55):
                continue
            if out_txt.count("\n") > 3:
                out_txt = " ".join(
                    re.sub(r"^\d+\.\s*", "", ln.strip())
                    for ln in out_txt.splitlines()
                    if ln.strip()
                )
            if any(p.search(out_txt) for p in ai_patterns):
                continue

            combined_hint = f"{inst_txt} {out_txt}".lower()
            if _LEGAL_AI_RE.search(combined_hint):
                dom = "official_legal"
            elif _FICTION_AI_RE.search(combined_hint):
                dom = "fiction_literature"
            elif _ACADEMIC_AI_RE.search(combined_hint):
                dom = "academic"
            else:
                dom = "news"

            pools[dom].append(
                {
                    "text": out_txt,
                    "label": 1,
                    "domain": dom,
                    "generator": "Alpaca-Kazakh-LLM",
                    "source": "AmanMussa/kazakh-instruction-v2",
                }
            )

    global_seen: Set[str] = set()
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


def generate_kaggle_t4_kernel_files(root_dir: str) -> Dict[str, str]:
    """
    Writes the self-contained Kaggle T4 multi-LLM generation script and metadata
    to `kaggle_runner/kernels/kazai_bench_v2_generator/`.
    """
    kernel_dir = os.path.join(root_dir, "kaggle_runner", "kernels", "kazai_bench_v2_generator")
    os.makedirs(kernel_dir, exist_ok=True)

    kernel_py = os.path.join(kernel_dir, "kernel.py")
    kernel_meta = os.path.join(kernel_dir, "kernel-metadata.json")

    script_content = '''# -*- coding: utf-8 -*-
"""
Kaggle T4 Multi-LLM Generator Kernel for KazAI-Bench v2.
Generates marker-free Kazakh completions across 5 functional genres using 4-bit NF4 open LLMs:
  - Qwen/Qwen2.5-7B-Instruct
  - meta-llama/Llama-3.1-8B-Instruct
  - google/gemma-2-9b-it
  - inceptionai/Llama-3.1-Sherkala-8B-Chat
"""

import json
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODELS = [
    "Qwen/Qwen2.5-7B-Instruct",
    "google/gemma-2-9b-it",
    "meta-llama/Llama-3.1-8B-Instruct",
    "inceptionai/Llama-3.1-Sherkala-8B-Chat",
]


def run_generation(prompts_path: str, output_path: str) -> None:
    with open(prompts_path, "r", encoding="utf-8") as f:
        prompts = json.load(f)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    results = []
    for model_id in MODELS:
        model_prompts = [p for p in prompts if p.get("generator_id") == model_id]
        if not model_prompts:
            continue
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        for item in model_prompts:
            inputs = tokenizer(item["prompt"], return_tensors="pt").to(model.device)
            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=160,
                    do_sample=True,
                    temperature=0.75,
                    top_p=0.92,
                    repetition_penalty=1.12,
                )
            gen_text = tokenizer.decode(
                out_ids[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            ).strip()
            results.append({
                "genre": item["genre"],
                "label": 1,
                "generator": model_id,
                "prompt": item["prompt"],
                "text": gen_text,
            })
        del model
        torch.cuda.empty_cache()

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    in_path = "/kaggle/input/kazai-bench-v2-prompts/kazai_bench_v2_prompts.json"
    out_path = "/kaggle/working/kazai_bench_v2_kaggle_generations.json"
    if os.path.isfile(in_path):
        run_generation(in_path, out_path)
'''

    meta_content = {
        "id": "nka1i/kazai-bench-v2-multi-llm-generator",
        "title": "KazAI-Bench v2 Multi-LLM Generator",
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "true",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }

    with open(kernel_py, "w", encoding="utf-8") as f:
        f.write(script_content)
    with open(kernel_meta, "w", encoding="utf-8") as f:
        json.dump(meta_content, f, indent=2)

    return {"kernel_py": kernel_py, "kernel_metadata_json": kernel_meta}
