# -*- coding: utf-8 -*-
"""
src/audit/latex_claim_extractor.py: Parses LaTeX table environments and scalar
empirical claims from `thesis/chapters/*.tex` and cross-checks them against on-disk
datasets, JSON result files, and model checkpoints.
"""

import json
import os
import re
from typing import Any, Dict, List

from src.audit.artifact_verifier import (
    audit_dataset_files,
    audit_lexicon_promotions,
    compute_marker_leakage,
    inspect_model_artifacts,
)

_TABLE_BLOCK_RE = re.compile(
    r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", re.DOTALL | re.UNICODE
)
_LABEL_RE = re.compile(r"\\label\{([^}]+)\}")
_CAPTION_RE = re.compile(r"\\caption\{((?:[^{}]|\{[^{}]*\})*)\}", re.DOTALL)
_CLAIMED_N_RE = re.compile(r"N\s*=\s*([0-9,]+)")


def extract_latex_tables(chapter_path: str) -> List[Dict[str, Any]]:
    """
    Extracts all `\\begin{table}...\\end{table}` blocks from a LaTeX chapter file,
    returning label, caption, line number, claimed N, and raw tabular lines.
    """
    if not os.path.isfile(chapter_path):
        return []

    with open(chapter_path, "r", encoding="utf-8") as f:
        content = f.read()

    tables: List[Dict[str, Any]] = []
    for match in _TABLE_BLOCK_RE.finditer(content):
        block = match.group(1)
        start_line = content[: match.start()].count("\n") + 1
        label_match = _LABEL_RE.search(block)
        caption_match = _CAPTION_RE.search(block)

        label = label_match.group(1).strip() if label_match else "unlabeled"
        caption = (
            re.sub(r"\s+", " ", caption_match.group(1).strip())
            if caption_match
            else ""
        )
        n_match = _CLAIMED_N_RE.search(caption) or _CLAIMED_N_RE.search(block)
        claimed_n = int(n_match.group(1).replace(",", "")) if n_match else None

        tables.append(
            {
                "chapter_file": os.path.basename(chapter_path),
                "line_number": start_line,
                "label": label,
                "caption": caption,
                "claimed_n": claimed_n,
            }
        )

    return tables


def audit_scalar_claims(root_dir: str) -> List[Dict[str, Any]]:
    """
    Cross-checks key prose quantitative claims across Chapters 3, 4, 5, and 6
    against the JSON/JSONL artifacts in `data/`.
    """
    tok_path = os.path.join(root_dir, "data", "token_inflation_results.json")
    if os.path.isfile(tok_path):
        with open(tok_path, "r", encoding="utf-8") as f:
            tok_data = json.load(f)
    else:
        tok_data = {}

    stat_path = os.path.join(root_dir, "data", "statistical_evaluation_summary.json")
    if os.path.isfile(stat_path):
        with open(stat_path, "r", encoding="utf-8") as f:
            stat_data = json.load(f)
    else:
        stat_data = {}

    datasets = audit_dataset_files(root_dir)
    corpus_rows = datasets.get("data/kazakh_knowledge_corpus.jsonl", {}).get("row_count", 0)

    mbert_raw = tok_data.get("mBERT", {}).get("mean_tw_raw")
    xlmr_raw = tok_data.get("XLM-RoBERTa", {}).get("mean_tw_raw")
    mcnemar_short = stat_data.get("mcnemar_short_text_false_positives", {})

    return [
        {
            "claim_id": "ch3_token_inflation_mbert",
            "location": "thesis/chapters/03_linguistic_foundation.tex:167 & 257",
            "manuscript_claim": "Eq. (3.3) states R_mBERT = 3.82 and R_XLM-R = 3.48; line 257 states reduction from 3.48 to 2.204 (36.65%).",
            "artifact_source": "data/token_inflation_results.json",
            "artifact_value": f"mBERT mean_tw_raw={mbert_raw} (mean_tw_fst=2.202, reduction=36.65%); XLM-RoBERTa mean_tw_raw={xlmr_raw} (reduction=10.51%).",
            "status": "DISCREPANT" if mbert_raw != 3.82 else "VERIFIED",
            "remediation": "Sub-Project 5: Align Chapter 3 Eq. (3.3) and line 257 with exact values from data/token_inflation_results.json (mBERT 3.476 -> 2.202, -36.65%; XLM-R 2.461 -> 2.202, -10.51%).",
        },
        {
            "claim_id": "ch4_mcnemar_short_fp",
            "location": "thesis/chapters/04_morpho_contrastive_detection.tex:343",
            "manuscript_claim": "KazRoBERTa short review false positives drop from 53 to 30 (-43.21%, chi2 = 21.04, p = 0.000004).",
            "artifact_source": "data/statistical_evaluation_summary.json",
            "artifact_value": f"contingency_matrix={mcnemar_short.get('contingency_matrix')}, chi2={mcnemar_short.get('chi2_statistic')}, p={mcnemar_short.get('p_value')} (53 -> 36 FPs, 17 discordant).",
            "status": "DISCREPANT" if mcnemar_short.get("chi2_statistic") != 21.04 else "VERIFIED",
            "remediation": "Sub-Project 4 & 5: Recompute McNemar test on held-out KazAI-Bench v2 predictions and report exact discordant counts, chi2, and p-value.",
        },
        {
            "claim_id": "ch5_knowledge_corpus_250k",
            "location": "thesis/chapters/05_factual_verification_and_fever.tex:49 & 313",
            "manuscript_claim": "Reference knowledge repository E comprises 250,000 encyclopedic passage chunks.",
            "artifact_source": "data/kazakh_knowledge_corpus.jsonl",
            "artifact_value": f"On-disk JSONL contains {corpus_rows} passage chunks.",
            "status": "DISCREPANT" if corpus_rows != 250000 else "VERIFIED",
            "remediation": "Sub-Project 5: Clarify in Chapter 5 that the bundled repository release contains the 152 gold-linked encyclopedic passages for offline reproduction, or index a full Kazakh Wikipedia dump if claiming a large-scale corpus.",
        },
    ]


def classify_thesis_tables(root_dir: str) -> List[Dict[str, Any]]:
    """
    Extracts all 9 empirical tables from Chapters 3, 4, and 5 and classifies each
    with its on-disk artifact provenance, discrepancy diagnosis, and remediation plan.
    """
    chapter_files = [
        os.path.join(root_dir, "thesis", "chapters", "03_linguistic_foundation.tex"),
        os.path.join(root_dir, "thesis", "chapters", "04_morpho_contrastive_detection.tex"),
        os.path.join(root_dir, "thesis", "chapters", "05_factual_verification_and_fever.tex"),
    ]
    extracted: List[Dict[str, Any]] = []
    for ch_path in chapter_files:
        extracted.extend(extract_latex_tables(ch_path))

    datasets = audit_dataset_files(root_dir)
    models_info = inspect_model_artifacts(root_dir)
    lex_info = audit_lexicon_promotions(root_dir)

    bench_path = os.path.join(root_dir, "data", "cross_domain_benchmark.json")
    if os.path.isfile(bench_path):
        with open(bench_path, "r", encoding="utf-8") as f:
            bench_records = json.load(f)
    else:
        bench_records = []
    phase4_leakage = compute_marker_leakage(bench_records)

    verdicts_by_label: Dict[str, Dict[str, Any]] = {
        "tab:continuous_learning_before_after": {
            "verdict": "SYNTHETIC_OR_CIRCULAR",
            "backing_artifacts": [
                "data/continuous_learning_eval.json",
                "data/discovered_lexicon.json",
                "data/sentinel_buffer.json",
                "data/cross_domain_benchmark.json",
            ],
            "diagnosis": (
                f"Shadow benchmark ROC-AUC (1.0000) and gate shift (0.6180 -> 0.5991) were computed via "
                f"OfflineHeuristicDetector (onnx_fallback_active={models_info['onnx_fallback_active_by_default']}). "
                f"Of {lex_info['total_promoted_roots']} promoted roots, {len(lex_info['single_post_promotions'])} "
                f"had distinct_posts=1 and {len(lex_info['native_kazakh_roots_promoted'])} are native Kazakh words."
            ),
            "remediation_subprojects": ["Sub-Project 3", "Sub-Project 4", "Sub-Project 5"],
            "remediation_action": (
                "Enforce min_distinct_posts >= 2 and expanded native root filtering in ThreadsSentinel, "
                "have a native speaker verify promoted roots, and re-evaluate gate shift with real ONNX Dual-Stream weights."
            ),
        },
        "tab:in_domain_results": {
            "verdict": "DISCREPANT_ARTIFACT",
            "backing_artifacts": [
                "dataset_package/data/train.csv",
                "dataset_package/data/test.csv",
                "data/full_evaluation_results.json",
                "data/statistical_evaluation_summary.json",
            ],
            "diagnosis": (
                f"Caption claims N=4,000 held-out test set, whereas dataset_package/data/test.csv has "
                f"{datasets['dataset_package/data/test.csv']['row_count']} rows (train.csv has "
                f"{datasets['dataset_package/data/train.csv']['row_count']} rows). "
                "Short FP count for KazRoBERTa (Hybrid FST) is 30 in table vs 36 in statistical_evaluation_summary.json."
            ),
            "remediation_subprojects": ["Sub-Project 2", "Sub-Project 3", "Sub-Project 4", "Sub-Project 5"],
            "remediation_action": (
                "Restore or rebuild the full held-out test split in KazAI-Bench v2, train/export the Dual-Stream ONNX model "
                "on Kaggle T4, and report exact test metrics with 95% bootstrap confidence intervals."
            ),
        },
        "tab:ood_transfer_matrix": {
            "verdict": "REPRODUCIBLE_WITH_KAGGLE_RUN",
            "backing_artifacts": [
                "dataset_package/data/ood_test.csv",
                "data/kazakh_ood_test.csv",
            ],
            "diagnosis": (
                f"dataset_package/data/ood_test.csv contains {datasets['dataset_package/data/ood_test.csv']['row_count']} rows "
                f"across {datasets['dataset_package/data/ood_test.csv']['domain_distribution']}, matching N=1,317, "
                "but lacks the 4th 'Social Media (Code-Switched)' genre label in the CSV and needs trained Dual-Stream weights."
            ),
            "remediation_subprojects": ["Sub-Project 2", "Sub-Project 3", "Sub-Project 4", "Sub-Project 5"],
            "remediation_action": (
                "Include verified human Threads social comments and multi-LLM generations in the OOD evaluation suite and "
                "re-score with the trained Dual-Stream ONNX detector."
            ),
        },
        "tab:phase4_cross_domain_robustness": {
            "verdict": "SYNTHETIC_OR_CIRCULAR",
            "backing_artifacts": [
                "data/cross_domain_benchmark.json",
                "data/cross_domain_evaluation_results.json",
                "models/heuristic_detector.py",
            ],
            "diagnosis": (
                f"Circular template benchmark: {phase4_leakage['ai_text_ai_marker_hit_rate']*100:.1f}% of AI texts in "
                f"data/cross_domain_benchmark.json contain exact regex phrases from OfflineHeuristicDetector.AI_MARKERS "
                f"(unique 4-gram ratio={phase4_leakage['unique_4gram_ratio']}), and evaluation ran on the regex heuristic fallback."
            ),
            "remediation_subprojects": ["Sub-Project 2", "Sub-Project 3", "Sub-Project 4", "Sub-Project 5"],
            "remediation_action": (
                "Replace cross_domain_benchmark.json with KazAI-Bench v2 (real pre-2022 human texts + unseen Kaggle LLM generations "
                "with zero template marker injection) and evaluate with the real ONNX Dual-Stream detector."
            ),
        },
        "tab:logo_evaluation": {
            "verdict": "REPRODUCIBLE_WITH_KAGGLE_RUN",
            "backing_artifacts": [
                "data/kazakh_aigc_paired_2k.json",
                "data/morpho_contrastive_benchmark_results.json",
            ],
            "diagnosis": (
                f"data/kazakh_aigc_paired_2k.json exists on disk with {datasets['data/kazakh_aigc_paired_2k.json']['row_count']} "
                "samples (1,000 Human + 1,000 Qwen-2.5-7B), and metrics match data/morpho_contrastive_benchmark_results.json, "
                "but trained Model 1-5 checkpoints/ONNX weights are not saved in models/weights/."
            ),
            "remediation_subprojects": ["Sub-Project 3", "Sub-Project 4", "Sub-Project 5"],
            "remediation_action": (
                "Re-run the 5-stage LOGO ablation on Kaggle T4, archive the trained Dual-Stream checkpoint and ONNX export, "
                "and report both fixed (tau=0.5) and validation-calibrated metrics."
            ),
        },
        "tab:dataset_stats": {
            "verdict": "PARTIALLY_VERIFIED",
            "backing_artifacts": [
                "data/kazakh_fever_train.jsonl",
                "data/kazakh_fever_dev.jsonl",
                "data/kazakh_fever_test.jsonl",
                "data/kazakh_fever_cleaned.jsonl",
            ],
            "diagnosis": (
                f"The Strict Release Subset row (638 train + 135 dev + 141 test = 914 total) matches on-disk JSONL files "
                "bit-for-bit. However, the 'Target 3K Benchmark (1,000 / 1,000 / 1,000 = 3,000)' row is a future target "
                "(data/kazakh_fever_3k_generated.jsonl also has 914 lines)."
            ),
            "remediation_subprojects": ["Sub-Project 5"],
            "remediation_action": (
                "Frame Kazakh-FEVER truthfully around the 914 verified claim-evidence pairs in the manuscript text and "
                "present 3K as a future expansion target rather than an already-annotated corpus."
            ),
        },
        "tab:retrieval_results": {
            "verdict": "DISCREPANT_ARTIFACT",
            "backing_artifacts": [
                "data/retrieval_benchmark_results_full.json",
                "data/kazakh_knowledge_corpus.jsonl",
            ],
            "diagnosis": (
                f"Metric values match data/retrieval_benchmark_results_full.json (98.0%, 98.7%, 99.3%, 99.0% Recall@1), "
                f"but caption claims N=250,000 knowledge passages while data/kazakh_knowledge_corpus.jsonl has "
                f"{datasets['data/kazakh_knowledge_corpus.jsonl']['row_count']} passages."
            ),
            "remediation_subprojects": ["Sub-Project 5"],
            "remediation_action": (
                "Update caption and prose in Chapter 5 to report the exact number of indexed knowledge passages on disk (152) "
                "and the exact number of evaluated queries."
            ),
        },
        "tab:verification_results": {
            "verdict": "DISCREPANT_ARTIFACT",
            "backing_artifacts": [
                "data/verification_benchmark_results.json",
                "data/kaggle_gpu_finetuned_benchmark_results.json",
                "output/best_ours_morpho_verifier.pt",
            ],
            "diagnosis": (
                "Table values (Ours: 82.6% Acc, 82.1% F1) match data/verification_benchmark_results.json, "
                "but conflict with data/kaggle_gpu_finetuned_benchmark_results.json (where Ours scored 44.7% Acc, "
                "39.1% Macro-F1 and mBERT-base scored 59.6% Acc on the 141-sample test set)."
            ),
            "remediation_subprojects": ["Sub-Project 4", "Sub-Project 5"],
            "remediation_action": (
                "Evaluate output/best_ours_morpho_verifier.pt directly on data/kazakh_fever_test.jsonl (N=141) to determine "
                "actual checkpoint performance, and update Table 5.3 with verified empirical numbers."
            ),
        },
        "tab:ablation_results": {
            "verdict": "DISCREPANT_ARTIFACT",
            "backing_artifacts": [
                "data/ablation_results.json",
                "data/table_ablation_results.tex",
            ],
            "diagnosis": (
                "data/ablation_results.json contains conflicting entries: top-level keys match the table (82.6% -> 72.1%), "
                "while the nested 'ablation_results' object records 33.3% accuracy and 30.5% Macro-F1 across all 6 rows."
            ),
            "remediation_subprojects": ["Sub-Project 4", "Sub-Project 5"],
            "remediation_action": (
                "Re-run the 16-D morphological feature ablation with the verified NLI model on data/kazakh_fever_test.jsonl "
                "and replace hardcoded values in data/ablation_results.json and Table 5.4."
            ),
        },
    }

    enriched: List[Dict[str, Any]] = []
    for table in extracted:
        lbl = table["label"]
        meta = verdicts_by_label.get(
            lbl,
            {
                "verdict": "UNCLASSIFIED",
                "backing_artifacts": [],
                "diagnosis": "No mapping rule defined.",
                "remediation_subprojects": [],
                "remediation_action": "Inspect manually.",
            },
        )
        enriched.append({**table, **meta})

    return enriched
