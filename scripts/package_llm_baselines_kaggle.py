#!/usr/bin/env python3
"""
Package N=141 Kazakh-FEVER test set and corpus into a self-contained Kaggle GPU
evaluation script for additional zero-shot baselines:
  1. joeddav/xlm-roberta-large-xnli (Zero-shot NLI)
  2. Qwen/Qwen2.5-7B-Instruct (Zero-shot LLM)

Replicates the exact prepare_nli_pairs() logic from scripts/train_nli_verifier.py.
"""

import base64
import gzip
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEST_PATH = ROOT / "data" / "kazakh_fever_test.jsonl"
CORPUS_PATH = ROOT / "data" / "kazakh_knowledge_corpus.jsonl"
OUT_SCRIPT = ROOT / "kaggle_runner_llm_eval" / "eval_llm_baselines_kernel.py"


def encode_file_gz_b64(path: Path) -> str:
    raw = path.read_bytes()
    compressed = gzip.compress(raw, compresslevel=9)
    return base64.b64encode(compressed).decode("ascii")


KERNEL_TEMPLATE = '''#!/usr/bin/env python3
"""Self-contained Kaggle GPU evaluation on N=141 Kazakh-FEVER test set."""

import base64
import gc
import gzip
import json
import os
import re
import time
from collections import Counter

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

TEST_JSONL_GZ_B64 = "__TEST_B64__"
CORPUS_JSONL_GZ_B64 = "__CORPUS_B64__"

LABELS = ["SUPPORTED", "REFUTES", "NOT_ENOUGH_INFO"]


def decode_jsonl(b64_str):
    raw = gzip.decompress(base64.b64decode(b64_str)).decode("utf-8")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def normalize_label(label: str) -> str:
    if not label:
        return "NOT_ENOUGH_INFO"
    upper = str(label).strip().upper()
    if upper in {"SUPPORTS", "SUPPORTED", "ENTAILMENT", "TRUE", "FACT"}:
        return "SUPPORTED"
    if upper in {"REFUTES", "REFUTED", "CONTRADICTION", "FALSE"}:
        return "REFUTES"
    if upper in {"NOT_ENOUGH_INFO", "NOT ENOUGH INFO", "NEI", "NEUTRAL", "UNVERIFIED"}:
        return "NOT_ENOUGH_INFO"
    return "NOT_ENOUGH_INFO"


def _extract_sentences(text: str):
    if not text or not text.strip():
        return []
    sents = re.split(r"(?<=[.!?])\\s+", text.strip())
    return [s.strip() for s in sents if len(s.strip()) > 10]


def _find_hard_distractor_sentence(claim: str, article_text: str) -> str:
    sents = _extract_sentences(article_text)
    if not sents:
        return article_text.strip()
    claim_tokens = set(re.findall(r"[а-яәіңғүұқөһa-z0-9]+", claim.lower()))
    best_sent = sents[0]
    best_score = -1.0
    for s in sents:
        s_tokens = set(re.findall(r"[а-яәіңғүұқөһa-z0-9]+", s.lower()))
        if not s_tokens or not claim_tokens:
            continue
        inter = len(claim_tokens & s_tokens)
        union = len(claim_tokens | s_tokens)
        score = inter / max(1, union)
        if score > best_score:
            best_score = score
            best_sent = s
    return best_sent


def prepare_nli_pairs(claims, corpus_map):
    pairs = []
    for c in claims:
        norm_label = normalize_label(c.get("label", ""))
        claim_text = str(c.get("claim", "")).strip()
        article_title = str(c.get("article_title", "")).strip()
        article_text = corpus_map.get(article_title, "")

        ev_sentences = c.get("evidence_sentences", [])
        if norm_label in ("SUPPORTED", "REFUTES"):
            if ev_sentences:
                ev = " ".join(str(s).strip() for s in ev_sentences if str(s).strip())
            elif article_text:
                ev = article_text.strip()
            else:
                ev = str(c.get("evidence", "")).strip()
        else:
            if article_text:
                ev = _find_hard_distractor_sentence(claim_text, article_text)
            else:
                ev = str(c.get("evidence", "")).strip()

        pairs.append({
            "id": c.get("id", ""),
            "claim": claim_text,
            "evidence": ev,
            "label": norm_label,
        })
    return pairs


def compute_metrics(y_true, y_pred):
    n = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = (correct / n) * 100.0 if n else 0.0

    per_class = {}
    f1s = []
    for lbl in LABELS:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "precision": round(prec * 100.0, 2),
            "recall": round(rec * 100.0, 2),
            "f1": round(f1 * 100.0, 2),
            "support": sum(1 for t in y_true if t == lbl),
        }
        f1s.append(f1)

    macro_f1 = (sum(f1s) / len(f1s)) * 100.0
    cm = {t_lbl: {p_lbl: 0 for p_lbl in LABELS} for t_lbl in LABELS}
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1

    return {
        "n_total": n,
        "correct": correct,
        "accuracy": round(accuracy, 2),
        "macro_f1": round(macro_f1, 2),
        "fever_score": round(accuracy, 2),
        "hard_nei_f1": per_class["NOT_ENOUGH_INFO"]["f1"],
        "per_class": per_class,
        "confusion_matrix": cm,
        "pred_distribution": dict(Counter(y_pred)),
    }


def eval_xlm_roberta_xnli(pairs, device):
    model_id = "joeddav/xlm-roberta-large-xnli"
    print(f"\\n=== Evaluating {model_id} ===")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, torch_dtype=dtype
    ).to(device)
    model.eval()

    id2label = {int(k): str(v).strip().upper() for k, v in model.config.id2label.items()}
    print("Model id2label:", id2label)

    def map_xnli_label(raw_lbl):
        u = raw_lbl.upper()
        if "ENTAIL" in u:
            return "SUPPORTED"
        if "CONTRADICT" in u:
            return "REFUTES"
        if "NEUTRAL" in u:
            return "NOT_ENOUGH_INFO"
        raise ValueError(f"Unexpected XNLI label: {raw_lbl}")

    preds = []
    batch_size = 16
    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            premises = [p["evidence"] for p in batch]
            hypotheses = [p["claim"] for p in batch]
            enc = tokenizer(
                premises,
                hypotheses,
                truncation=True,
                max_length=512,
                padding=True,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits
            pred_ids = torch.argmax(logits, dim=-1).tolist()
            for pid in pred_ids:
                preds.append(map_xnli_label(id2label[int(pid)]))

    elapsed = time.time() - t0
    metrics = compute_metrics([p["label"] for p in pairs], preds)
    metrics["model_id"] = model_id
    metrics["elapsed_sec"] = round(elapsed, 2)
    print(f"{model_id} metrics:", json.dumps(metrics, ensure_ascii=False))

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


def parse_llm_label(raw_text: str):
    upper = raw_text.strip().upper()
    # Direct line/token matches first
    for tok in upper.replace(":", " ").replace(".", " ").replace(",", " ").split():
        if tok in {"SUPPORTED", "SUPPORTS"}:
            return "SUPPORTED", True
        if tok in {"REFUTES", "REFUTED"}:
            return "REFUTES", True
        if tok in {"NOT_ENOUGH_INFO", "NEI"}:
            return "NOT_ENOUGH_INFO", True
    if "NOT ENOUGH INFO" in upper or "NOT_ENOUGH_INFO" in upper:
        return "NOT_ENOUGH_INFO", True
    if "REFUTE" in upper or "CONTRADICT" in upper or "FALSE" in upper:
        return "REFUTES", True
    if "SUPPORT" in upper or "ENTAIL" in upper or "TRUE" in upper:
        return "SUPPORTED", True
    return "NOT_ENOUGH_INFO", False


def eval_qwen25_7b(pairs):
    model_id = "Qwen/Qwen2.5-7B-Instruct"
    print(f"\\n=== Evaluating {model_id} ===")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.eval()

    system_msg = (
        "You are an expert Kazakh fact-verification classifier. "
        "Given an Evidence passage and a Claim in Kazakh, classify whether the Evidence supports the Claim. "
        "Output EXACTLY ONE label from: SUPPORTED, REFUTES, NOT_ENOUGH_INFO.\\n"
        "- SUPPORTED: The evidence clearly proves the claim is true.\\n"
        "- REFUTES: The evidence directly contradicts the claim.\\n"
        "- NOT_ENOUGH_INFO: The evidence is insufficient or only tangentially related to verify or refute the claim.\\n"
        "Respond with the single label word only, without explanation."
    )

    preds = []
    unparsed_count = 0
    sample_outputs = []

    with torch.no_grad():
        for idx, item in enumerate(pairs):
            user_msg = f"Evidence: {item['evidence']}\\n\\nClaim: {item['claim']}\\n\\nLabel:"
            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ]
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(
                prompt_text,
                return_tensors="pt",
                truncation=True,
                max_length=1536,
            ).to(model.device)
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=24,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            new_tokens = gen_ids[0][inputs["input_ids"].shape[1] :]
            raw_out = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            lbl, parsed_ok = parse_llm_label(raw_out)
            if not parsed_ok:
                unparsed_count += 1
            preds.append(lbl)
            if idx < 10 or not parsed_ok:
                sample_outputs.append({
                    "id": item["id"],
                    "gold": item["label"],
                    "pred": lbl,
                    "parsed_ok": parsed_ok,
                    "raw": raw_out,
                })
            if (idx + 1) % 25 == 0:
                print(f"Processed {idx + 1}/{len(pairs)} claims...")

    elapsed = time.time() - t0
    metrics = compute_metrics([p["label"] for p in pairs], preds)
    metrics["model_id"] = model_id
    metrics["elapsed_sec"] = round(elapsed, 2)
    metrics["unparsed_count"] = unparsed_count
    metrics["sample_outputs"] = sample_outputs[:15]
    print(f"{model_id} metrics:", json.dumps(metrics, ensure_ascii=False))

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


def main():
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("Device count:", torch.cuda.device_count())
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}:", torch.cuda.get_device_name(i))

    claims = decode_jsonl(TEST_JSONL_GZ_B64)
    corpus = decode_jsonl(CORPUS_JSONL_GZ_B64)
    corpus_map = {str(r.get("title", "")).strip(): str(r.get("text", "")).strip() for r in corpus}
    pairs = prepare_nli_pairs(claims, corpus_map)
    print(f"Prepared {len(pairs)} NLI test pairs. Label counts:", Counter(p["label"] for p in pairs))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = {
        "n_test": len(pairs),
        "label_distribution": dict(Counter(p["label"] for p in pairs)),
        "models": {},
    }

    results["models"]["xlm-roberta-large-xnli"] = eval_xlm_roberta_xnli(pairs, device)
    results["models"]["Qwen2.5-7B-Instruct"] = eval_qwen25_7b(pairs)

    out_path = "/kaggle/working/llm_baselines_n141_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("Saved results to", out_path)


if __name__ == "__main__":
    main()
'''


def main():
    test_b64 = encode_file_gz_b64(TEST_PATH)
    corpus_b64 = encode_file_gz_b64(CORPUS_PATH)
    script = KERNEL_TEMPLATE.replace("__TEST_B64__", test_b64).replace("__CORPUS_B64__", corpus_b64)
    OUT_SCRIPT.parent.mkdir(parents=True, exist_ok=True)
    OUT_SCRIPT.write_text(script, encoding="utf-8")
    print(f"Wrote {OUT_SCRIPT} ({len(script):,} chars)")


if __name__ == "__main__":
    main()
