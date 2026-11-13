# -*- coding: utf-8 -*-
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
        hf_token = os.environ.get("HF_TOKEN") or None
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            token=hf_token,
            trust_remote_code=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            token=hf_token,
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
