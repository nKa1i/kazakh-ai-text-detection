# Sub-Project 2 Design Specification: KazAI-Bench v2 (Non-Template Human Corpora, Multi-LLM Generations & Anti-Circularity Gate)

**Date:** 2026-11-12  
**Repository:** `kazakh-ai-text-detection`  
**Target Scope:** Sub-Project 2 of 5 (Defense Remediation Roadmap)  
**Status:** Approved for Implementation

---

## 1. Problem Statement & Audit Findings from Sub-Project 1

The automated audit in Sub-Project 1 (`docs/reports/2026-11-12-claims-audit.md`) exposed three critical defects in the existing benchmark datasets:

1. **100% Regex Marker Circularity in Phase 4 (`data/cross_domain_benchmark.json`, $N=500$):**
   - Constructed by `scripts/build_cross_domain_benchmark.py` using combinatoric sentence pools (`HUMAN_DOMAIN_POOLS` and `AI_DOMAIN_POOLS`).
   - `100.00%` of AI texts contain exact phrases from `OfflineHeuristicDetector.AI_MARKERS`, and the corpus has a low unique 4-gram ratio (`0.1916`).
2. **Severe Text Duplication in Training and OOD Splits:**
   - `dataset_package/data/train.csv` ($N=8,848$) contains only `156` unique texts (`98.24%` duplicate rate, `0.0086` unique 4-gram ratio).
   - `dataset_package/data/ood_test.csv` ($N=1,317$) contains only `91` unique texts (`93.09%` duplicate rate).
   - `dataset_package/data/test.csv` contains only `67` rows (whereas Chapter 4 claims $N=4,000$).
   - `data/kazakh_aigc_paired_2k.json` ($N=2,000$) contains `1,000` unique `qwen_2.5_7b` GPU generations (`11.40%` AI marker hit rate, `0.7444` unique 4-gram ratio), but its `1,000` human records repeat just `70` unique reviews (`46.50%` overall duplicate rate).
3. **Un-isolated / Template Multi-Domain Splits (`data/kaz_mage_eval_6k.json` & `data/kaz_multi_domain_train_6k.json`):**
   - `news` and `wikipedia` partitions were assembled from combinatoric paragraph pools (`unique_4gram_ratio` between `0.0181` and `0.0365`, `ai_text_ai_marker_hit_rate` up to `93.0%`).

To ensure the Master's thesis evaluation measures genuine neural generalization rather than template memorization or regex self-matching, **Sub-Project 2** constructs **KazAI-Bench v2**: a 100% deduplicated, non-template benchmark suite with cryptographic SHA-256 split isolation and an automated anti-circularity gate.

---

## 2. Data Provenance & Architecture

### 2.1 Authentic Human Kazakh Text Sources (`label = 0`)

All human texts in **KazAI-Bench v2** are harvested from authentic, non-template human corpora, normalized for UTF-8 Kazakh Cyrillic, stripped of decorative emojis, and deduplicated by normalized SHA-256 hash:

1. **Local Verified Human Repositories:**
   - Unique authentic human consumer reviews from `dataset_package/data/train.csv`, `dataset_package/data/test.csv`, and `data/seed_human_reviews_1k.json` (~190 unique human reviews).
   - Verified human colloquial social posts from `data/threads_staged/*.json` and `data/sentinel_inbox/*.json`.
   - Gold encyclopedic passages from `data/kazakh_knowledge_corpus.jsonl` (152 unique passages) and `data/kazakh_fever_*.jsonl` evidence sentences.
2. **Public Open-Licensed Pre-LLM / Human Kazakh Datasets (Streamed & Cached in `data/raw_corpora_cache/`):**
   - `issai/LLM_Eval_Using_Kazakh` (`Datasets/KazQad_part.jsonl`, `Datasets/Belebele.jsonl`): ISSAI human-curated Kazakh encyclopedic, historical, scientific, and literary reading comprehension passages.
   - `kz-transformers/multidomain-kazakh-dataset` (`leipzig.csv`, `oscar.csv`, `kazakhBooks.csv`): Pre-2022 Leipzig, OSCAR, and Kazakh book passages filtered strictly for `predicted_language == 'kaz'` and Kazakh Cyrillic character ratio $\ge 0.85$.
   - `kkenbbi/kazakh_reviews_2gis` (`Reviews - Reviews.csv`) and `mangi-llm/Kazakh_Multi-Task_corpus` (`sentiment_analysis.jsonl`, `reading_comprehension.jsonl`): Authentic Kazakh consumer reviews and multi-domain human sentences.

### 2.2 Non-Template Machine-Generated Kazakh Sources (`label = 1`)

1. **Verified GPU Generations Already on Disk:**
   - `data/kazakh_aigc_paired_2k.json`: `1,000` unique `qwen_2.5_7b` consumer review generations (`ai_text_ai_marker_hit_rate = 11.40%`).
   - `data/kazakh_social_media_ai_1k.jsonl`: `1,000` unique GPU social media generations across `telegram`, `twitter`, `instagram`, `tiktok`, and `forum` personas (`ai_text_ai_marker_hit_rate = 7.00%`, `unique_4gram_ratio = 0.9964`), sanitized to remove decorative emojis.
2. **Public Non-Template LLM / Machine-Adapted Kazakh Corpora (Streamed & Cached in `data/raw_corpora_cache/`):**
   - `shayekh/kazakh-news-summarization-20k-adapted` (`data/train_0.jsonl`): LLM-remastered Kazakh news, legal, and public administration summaries.
   - `AmanMussa/kazakh-instruction-v2` (`kaz_instructions.json`): Machine-generated instruction outputs spanning academic, technical, legal, and narrative topics.
3. **Kaggle T4 Multi-LLM Generation Pipeline (`kaggle_runner/kernels/kazai_bench_v2_generator/`):**
   - Neutral prompt generator (`data/kazai_bench_v2_prompts.json`) and Kaggle GPU script (`kernel.py`) supporting `Qwen/Qwen2.5-7B-Instruct`, `meta-llama/Llama-3.1-8B-Instruct`, `google/gemma-2-9b-it`, and `inceptionai/Llama-3.1-Sherkala-8B-Chat`.
   - Prompts condition only on genre, topic keywords, and target word count—never referencing any marker from `OfflineHeuristicDetector`.

---

## 3. Module & File Decomposition

```
src/bench/
├── __init__.py
├── text_hygiene.py         # Emoji stripping, Kazakh Cyrillic script purity filter, SHA-256 hashing
├── human_harvester.py      # Harvests & caches authentic human texts across 5 genres + reviews
├── multi_llm_builder.py    # Harvests non-template AI texts, builds neutral prompts & Kaggle kernel
└── leakage_gate.py         # Enforces 0% duplication, 0 SHA-256 train/eval overlap, <25% marker hit rate, >=0.65 4-gram diversity
scripts/
└── build_kazai_bench_v2.py # CLI builder producing all KazAI-Bench v2 splits + audit report
kaggle_runner/kernels/kazai_bench_v2_generator/
├── kernel.py               # 4-bit NF4 multi-LLM Kaggle T4 generation script
└── kernel-metadata.json    # Kaggle kernel configuration
data/
├── kazai_bench_v2_cross_domain.json # 500 unique balanced docs (5 genres x 100: 50 human, 50 AI)
├── kazai_bench_v2_train.csv         # Deduplicated balanced training split
├── kazai_bench_v2_test.csv          # Deduplicated balanced in-domain & multi-domain held-out test split
├── kazai_bench_v2_prompts.json      # Neutral multi-LLM prompts for Kaggle T4 runs
└── kazai_bench_v2_audit.json        # Machine-readable verification metrics
docs/reports/
└── 2026-11-12-kazai-bench-v2-report.md # Human-readable benchmark provenance & leakage report
tests/
└── test_kazai_bench_v2.py  # Automated TDD test suite verifying all splits and gates
```

---

## 4. Scientific Invariants & Acceptance Criteria

Every dataset file generated by `scripts/build_kazai_bench_v2.py` must pass the following automated checks in `tests/test_kazai_bench_v2.py`:

1. **Zero Internal Duplication:** `duplicate_rate == 0.0` (every single text in `kazai_bench_v2_cross_domain.json`, `kazai_bench_v2_train.csv`, and `kazai_bench_v2_test.csv` has a unique normalized SHA-256 hash).
2. **Zero Train/Test Contamination:** The intersection of normalized SHA-256 hashes across `kazai_bench_v2_train.csv`, `kazai_bench_v2_test.csv`, and `kazai_bench_v2_cross_domain.json` is strictly empty (`overlap_count == 0`).
3. **Anti-Circularity Regex Gate:** On all splits, `compute_marker_leakage()` from Sub-Project 1 (`src/audit/artifact_verifier.py`) must report:
   - `ai_text_ai_marker_hit_rate < 0.25` (compared to `100.0%` in the old `cross_domain_benchmark.json`)
   - `unique_4gram_ratio >= 0.65` (compared to `0.1916` in the old `cross_domain_benchmark.json` and `0.0086` in the old `train.csv`)
   - `is_circular_or_template is False`
4. **Zero Decorative Emojis:** No decorative emojis in any Python file, prompt, benchmark text, JSON artifact, or Markdown report.
5. **Offline Reproducibility:** Once `data/raw_corpora_cache/` is populated on first run, `python scripts/build_kazai_bench_v2.py --offline` rebuilds all splits deterministically in under 10 seconds with zero network calls.
