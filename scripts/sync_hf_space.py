# -*- coding: utf-8 -*-
"""
scripts/sync_hf_space.py: Automated canonical-to-hf_space mirror sync and drift checker.

Usage:
    python scripts/sync_hf_space.py --check
    python scripts/sync_hf_space.py --sync
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from typing import Dict, List, Optional, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BUNDLE_ONLY_FILES: Tuple[str, ...] = (
    "hf_space/app.py",
    "hf_space/README.md",
    "hf_space/requirements.txt",
)

# Canonical source path (relative to repo root) -> hf_space destination path
MIRROR_MANIFEST: Tuple[Tuple[str, str], ...] = (
    # Root / API shared modules
    ("fst_analyzer.py", "hf_space/fst_analyzer.py"),
    ("api/morpheme_tokenizer.py", "hf_space/morpheme_tokenizer.py"),
    # Auto-FST v2 runtime modules (excludes stem_audit.py evaluation script)
    ("src/auto_fst/__init__.py", "hf_space/auto_fst/__init__.py"),
    ("src/auto_fst/guard.py", "hf_space/auto_fst/guard.py"),
    ("src/auto_fst/inducer.py", "hf_space/auto_fst/inducer.py"),
    ("src/auto_fst/normalizer.py", "hf_space/auto_fst/normalizer.py"),
    ("src/auto_fst/overlay.py", "hf_space/auto_fst/overlay.py"),
    ("src/auto_fst/phonology.py", "hf_space/auto_fst/phonology.py"),
    # Long-document chunking & aggregation (kaz_mage)
    ("kaz_mage/__init__.py", "hf_space/kaz_mage/__init__.py"),
    ("kaz_mage/aggregator.py", "hf_space/kaz_mage/aggregator.py"),
    ("kaz_mage/chunker.py", "hf_space/kaz_mage/chunker.py"),
    ("kaz_mage/data.py", "hf_space/kaz_mage/data.py"),
    ("kaz_mage/document.py", "hf_space/kaz_mage/document.py"),
    ("kaz_mage/sampler.py", "hf_space/kaz_mage/sampler.py"),
    # Inference & detection models (src/models/kazakh_tokenizer.py is canonical)
    ("models/__init__.py", "hf_space/models/__init__.py"),
    ("models/document_detector.py", "hf_space/models/document_detector.py"),
    ("models/domain_calibrator.py", "hf_space/models/domain_calibrator.py"),
    ("models/generator_profiler.py", "hf_space/models/generator_profiler.py"),
    ("models/generator_viz.py", "hf_space/models/generator_viz.py"),
    ("models/heuristic_detector.py", "hf_space/models/heuristic_detector.py"),
    ("src/models/kazakh_tokenizer.py", "hf_space/models/kazakh_tokenizer.py"),
    ("models/losses.py", "hf_space/models/losses.py"),
    ("models/morpho_contrastive_detector.py", "hf_space/models/morpho_contrastive_detector.py"),
    ("models/morpho_nli_verifier.py", "hf_space/models/morpho_nli_verifier.py"),
    ("models/pattern_prober.py", "hf_space/models/pattern_prober.py"),
    ("models/stylometric_features.py", "hf_space/models/stylometric_features.py"),
    # Quantized ONNX weights & vocab
    ("models/weights/model_config.json", "hf_space/models/weights/model_config.json"),
    ("models/weights/model_quantized.onnx", "hf_space/models/weights/model_quantized.onnx"),
    ("models/weights/vocab.json", "hf_space/models/weights/vocab.json"),
    # Gradio UI modules
    ("ui/__init__.py", "hf_space/ui/__init__.py"),
    ("ui/app.py", "hf_space/ui/app.py"),
    ("ui/file_loader.py", "hf_space/ui/file_loader.py"),
    ("ui/highlighting.py", "hf_space/ui/highlighting.py"),
    ("ui/linguistic_explainer.py", "hf_space/ui/linguistic_explainer.py"),
    ("ui/presets.py", "hf_space/ui/presets.py"),
    ("ui/sentence_analyzer.py", "hf_space/ui/sentence_analyzer.py"),
    # Verification & 2D Trust Matrix engine
    ("verification/__init__.py", "hf_space/verification/__init__.py"),
    ("verification/claim_extractor.py", "hf_space/verification/claim_extractor.py"),
    ("verification/evaluator.py", "hf_space/verification/evaluator.py"),
    ("verification/evidence.py", "hf_space/verification/evidence.py"),
    ("verification/fever_generator.py", "hf_space/verification/fever_generator.py"),
    ("verification/knowledge_store.py", "hf_space/verification/knowledge_store.py"),
    ("verification/nli_verifier.py", "hf_space/verification/nli_verifier.py"),
    ("verification/retriever.py", "hf_space/verification/retriever.py"),
    ("verification/trust_scorer.py", "hf_space/verification/trust_scorer.py"),
    ("verification/verifier.py", "hf_space/verification/verifier.py"),
    # Deployed runtime lexicons & knowledge corpus
    ("data/continuous_learning_eval.json", "hf_space/data/continuous_learning_eval.json"),
    ("data/continuous_learning_eval_v2.json", "hf_space/data/continuous_learning_eval_v2.json"),
    ("data/custom_slang_lexicon.json", "hf_space/data/custom_slang_lexicon.json"),
    ("data/discovered_lexicon.json", "hf_space/data/discovered_lexicon.json"),
    ("data/discovered_lexicon_v2.json", "hf_space/data/discovered_lexicon_v2.json"),
    ("data/kazakh_knowledge_corpus.jsonl", "hf_space/data/kazakh_knowledge_corpus.jsonl"),
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_parity(repo_root: str = _REPO_ROOT) -> Dict[str, List[str]]:
    """Checks exact byte parity across all mirrored files and presence of bundle-only files."""
    missing_src: List[str] = []
    missing_dst: List[str] = []
    drifted: List[str] = []
    missing_bundle_only: List[str] = []

    for rel in BUNDLE_ONLY_FILES:
        if not os.path.isfile(os.path.join(repo_root, rel)):
            missing_bundle_only.append(rel)

    for src_rel, dst_rel in MIRROR_MANIFEST:
        src_abs = os.path.join(repo_root, src_rel)
        dst_abs = os.path.join(repo_root, dst_rel)
        if not os.path.isfile(src_abs):
            missing_src.append(src_rel)
            continue
        if not os.path.isfile(dst_abs):
            missing_dst.append(dst_rel)
            continue
        if _sha256_file(src_abs) != _sha256_file(dst_abs):
            drifted.append(f"{src_rel} != {dst_rel}")

    return {
        "missing_src": missing_src,
        "missing_dst": missing_dst,
        "drifted": drifted,
        "missing_bundle_only": missing_bundle_only,
    }


def is_clean(report: Dict[str, List[str]]) -> bool:
    return not any(report.values())


def sync_bundle(repo_root: str = _REPO_ROOT) -> List[Tuple[str, str]]:
    """Copies any missing or drifted canonical files into hf_space/."""
    updated: List[Tuple[str, str]] = []
    for src_rel, dst_rel in MIRROR_MANIFEST:
        src_abs = os.path.join(repo_root, src_rel)
        dst_abs = os.path.join(repo_root, dst_rel)
        if not os.path.isfile(src_abs):
            raise FileNotFoundError(f"Canonical source file missing: {src_abs}")
        needs_copy = (not os.path.isfile(dst_abs)) or (_sha256_file(src_abs) != _sha256_file(dst_abs))
        if needs_copy:
            os.makedirs(os.path.dirname(dst_abs), exist_ok=True)
            shutil.copy2(src_abs, dst_abs)
            updated.append((src_rel, dst_rel))
    return updated


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check or synchronize canonical repository modules with hf_space/."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Exit 0 if all mirrored files match, else 1.")
    mode.add_argument("--sync", action="store_true", help="Copy drifted/missing canonical files into hf_space/.")
    parser.add_argument("--repo-root", default=_REPO_ROOT, help="Repository root path.")
    args = parser.parse_args(argv)

    if args.sync:
        updated = sync_bundle(args.repo_root)
        print(f"[sync_hf_space] Updated {len(updated)} file(s).")
        for src_rel, dst_rel in updated:
            print(f"  SYNCED: {src_rel} -> {dst_rel}")

    report = check_parity(args.repo_root)
    if is_clean(report):
        print(
            f"[sync_hf_space] OK: {len(MIRROR_MANIFEST)} mirrored files and "
            f"{len(BUNDLE_ONLY_FILES)} bundle files verified in exact parity."
        )
        return 0

    print("[sync_hf_space] PARITY FAILURE:", file=sys.stderr)
    for key, items in report.items():
        for item in items:
            print(f"  - {key}: {item}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
