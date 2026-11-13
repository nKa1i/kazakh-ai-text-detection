# -*- coding: utf-8 -*-
"""
src/auto_fst/stem_audit.py: Native-speaker stem audit exporter for Track 1 promoted roots.
Pairs each promoted root in discovered_lexicon.json with verified staged context snippets,
hardened guard checks, and pending native-speaker review placeholders (no fabricated verdicts).
"""

from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.auto_fst.guard import RESERVED_NATIVE_ROOTS, RegressionGuard

EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u26ff\u2700-\u27bf\ufe0f]")
_TOKEN_RE = re.compile(r"[а-яёәіңғүұқөһА-ЯЁӘІҢҒҮҰҚӨҺa-zA-Z0-9\-]+")

ALLOWED_REVIEWER_VERDICTS: List[str] = [
    "PENDING_NATIVE_REVIEW",
    "CONFIRMED_NATIVE",
    "CONFIRMED_LOANWORD",
]

_GENUINE_LOANWORD_NOTES: Dict[str, str] = {
    "билет": (
        "Established Russian-origin loanword ('билет'); "
        "single-post fast-tracked via voiceless_coda_assimilation."
    ),
    "официант": (
        "Established Russian-origin loanword ('официант'); "
        "single-post fast-tracked via voiceless_coda_assimilation."
    ),
}

_NATIVE_DIAGNOSTIC_NOTES: Dict[str, str] = {
    "қайнат": (
        "Standard native Kazakh causative verb ('қайна-' + '-т'); "
        "single-post fast-tracked; blocked by hardened RESERVED_NATIVE_ROOTS."
    ),
    "жиіркеніш": (
        "Standard native Kazakh lexicalized stem ('жиіркеніш'); "
        "single-post fast-tracked; blocked by hardened RESERVED_NATIVE_ROOTS."
    ),
    "мазақ": (
        "Standard native Kazakh stem ('мазақ'); "
        "single-post fast-tracked; blocked by hardened RESERVED_NATIVE_ROOTS."
    ),
    "қонақ": (
        "Standard native Kazakh noun ('қонақ'); "
        "single-post fast-tracked; blocked by hardened RESERVED_NATIVE_ROOTS."
    ),
    "ниет": (
        "Standard lexicalized Kazakh noun ('ниет'); "
        "single-post fast-tracked; blocked by hardened RESERVED_NATIVE_ROOTS."
    ),
    "сөйле": (
        "Standard native Kazakh verb ('сөйле'); "
        "promoted via multi_post_paradigm; blocked by hardened RESERVED_NATIVE_ROOTS."
    ),
    "сөйлеу": (
        "Inflected verbal-noun ('сөйле' + '-у') of native verb 'сөйле'; "
        "blocked by RESERVED_NATIVE_ROOTS and is_inflected_native_variant()."
    ),
    "қалдыр": (
        "Standard native Kazakh causative verb ('қал-' + '-дыр'); "
        "blocked by RESERVED_NATIVE_ROOTS and is_inflected_native_variant()."
    ),
}


def _strip_emojis(text: str) -> str:
    """Remove decorative emojis and collapse redundant whitespace."""
    cleaned = EMOJI_RE.sub("", text or "")
    return " ".join(cleaned.split())


def _load_verified_staged_comments(staged_dir: str) -> List[Dict[str, Any]]:
    """Load verified, non-discarded comments from staged JSON files."""
    if not staged_dir or not os.path.isdir(staged_dir):
        return []

    comments: List[Dict[str, Any]] = []
    for path in sorted(glob.glob(os.path.join(staged_dir, "*.json"))):
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception:
            continue
        if not isinstance(payload, dict) or not payload.get("verified", False):
            continue
        batch_id = str(payload.get("batch_id") or os.path.basename(path))
        for item in payload.get("items", []):
            if not isinstance(item, dict):
                continue
            if not item.get("verified") or item.get("discarded"):
                continue
            raw_text = str(item.get("text_anonymized") or item.get("text") or "").strip()
            clean_text = _strip_emojis(raw_text)
            if not clean_text:
                continue
            tokens = [t.lower() for t in _TOKEN_RE.findall(clean_text)]
            comments.append(
                {
                    "batch_id": batch_id,
                    "comment_id": str(item.get("comment_id") or ""),
                    "post_id": str(item.get("post_id") or ""),
                    "text": clean_text,
                    "tokens": tokens,
                }
            )
    return comments


def _collect_snippets_for_stem(
    stem: str,
    comments: List[Dict[str, Any]],
    limit: int = 2,
) -> List[Dict[str, str]]:
    """Collect up to `limit` unique verified context snippets matching `stem`."""
    stem_lower = stem.strip().lower()
    snippets: List[Dict[str, str]] = []
    seen_texts = set()

    for c in comments:
        if c["text"] in seen_texts:
            continue
        if any(tok == stem_lower or tok.startswith(stem_lower) for tok in c["tokens"]):
            seen_texts.add(c["text"])
            snippets.append(
                {
                    "batch_id": c["batch_id"],
                    "comment_id": c["comment_id"],
                    "post_id": c["post_id"],
                    "text": c["text"],
                }
            )
            if len(snippets) >= limit:
                break
    return snippets


def _render_markdown_worksheet(audit: Dict[str, Any]) -> str:
    """Render clean, zero-emoji Markdown worksheet for native-speaker verification."""
    lines: List[str] = [
        "# Track 1 Native-Speaker Stem Audit Worksheet",
        "",
        f"- Generated at: `{audit['generated_at']}`",
        f"- Lexicon source: `{audit['lexicon_path']}`",
        f"- Staged corpus: `{audit['staged_dir']}`",
        f"- Total promoted stems: **{audit['total_stems']}**",
        f"- Single-post fast-tracked stems (`distinct_posts < 2`): **{audit['single_post_fast_track_count']}**",
        f"- Multi-post paradigm stems (`distinct_posts >= 2`): **{audit['multi_post_paradigm_count']}**",
        f"- Preliminary native/inflected stems: **{audit['native_or_inflected_count']}**",
        f"- Preliminary genuine loanword stems: **{audit['genuine_loanword_count']}**",
        "",
        "## Review Instructions",
        "",
        "Every entry below starts with `reviewer_verdict: PENDING_NATIVE_REVIEW`. "
        "A native Kazakh reviewer should inspect each stem and its observed verified "
        "social context snippets and assign one of: "
        "`PENDING_NATIVE_REVIEW`, `CONFIRMED_NATIVE`, `CONFIRMED_LOANWORD`.",
        "",
        "## Summary Table",
        "",
        "| Stem | Rule | Posts | Occurrences | Affixes | Preliminary Classification | Guard Blocked | Reviewer Verdict |",
        "| --- | --- | ---: | ---: | --- | --- | --- | --- |",
    ]

    for entry in audit["stems"]:
        affixes_str = ", ".join(entry["observed_affixes"]) if entry["observed_affixes"] else "-"
        guard_flag = "Yes" if entry["in_hardened_reserved_guard"] else "No"
        lines.append(
            f"| `{entry['stem']}` | `{entry['promotion_rule']}` | "
            f"{entry['distinct_posts']} | {entry['occurrences']} | `{affixes_str}` | "
            f"`{entry['preliminary_classification']}` | {guard_flag} | `{entry['reviewer_verdict']}` |"
        )

    lines.extend(["", "## Stem Context Snippets for Review", ""])
    for idx, entry in enumerate(audit["stems"], start=1):
        lines.append(f"### {idx}. `{entry['stem']}`")
        lines.append(f"- Promotion rule: `{entry['promotion_rule']}`")
        lines.append(
            f"- Counts: `distinct_posts={entry['distinct_posts']}`, "
            f"`occurrences={entry['occurrences']}`, `harmony={entry['harmony']}`, `coda={entry['coda']}`"
        )
        lines.append(f"- Observed affixes: `{', '.join(entry['observed_affixes'])}`")
        lines.append(f"- Preliminary classification: `{entry['preliminary_classification']}`")
        lines.append(f"- Hardened guard blocked: `{entry['in_hardened_reserved_guard']}`")
        lines.append(f"- Linguistic note: {entry['linguistic_note']}")
        lines.append(f"- Reviewer verdict: `{entry['reviewer_verdict']}`")
        lines.append(f"- Allowed verdicts: `{', '.join(entry['allowed_verdicts'])}`")
        if entry["context_snippets"]:
            lines.append("- Observed verified context snippets:")
            for s_idx, snip in enumerate(entry["context_snippets"], start=1):
                lines.append(
                    f"  {s_idx}. (`{snip['batch_id']}` / `{snip['comment_id']}`) {snip['text']}"
                )
        else:
            lines.append("- Observed verified context snippets: None found in staged directory.")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def build_native_speaker_stem_audit(
    lexicon_path: str = "data/discovered_lexicon.json",
    staged_dir: str = "data/threads_staged",
    output_json_path: str = "data/native_speaker_stem_audit.json",
    output_md_path: str = "docs/reports/2026-11-13-native-speaker-stem-audit.md",
) -> Dict[str, Any]:
    """
    Build a structured native-speaker audit worksheet for all stems in `lexicon_path`,
    pairing each stem with up to 2 verified context snippets from `staged_dir` and
    hardened guard status while keeping `reviewer_verdict` strictly `PENDING_NATIVE_REVIEW`.
    """
    with open(lexicon_path, "r", encoding="utf-8") as f:
        lex_payload = json.load(f)

    roots_dict: Dict[str, Any] = (
        lex_payload.get("roots", lex_payload) if isinstance(lex_payload, dict) else {}
    )
    comments = _load_verified_staged_comments(staged_dir)
    guard = RegressionGuard()

    stem_entries: List[Dict[str, Any]] = []
    single_post_count = 0
    multi_post_count = 0
    native_count = 0
    loanword_count = 0

    for stem, meta in roots_dict.items():
        if not isinstance(meta, dict):
            meta = {}
        canon = str(stem).strip().lower()
        distinct_posts = int(meta.get("distinct_posts", 1))
        occurrences = int(meta.get("occurrences", distinct_posts))
        promotion_rule = str(meta.get("promotion_rule", ""))
        observed_affixes = [str(a) for a in meta.get("observed_affixes", [])]
        harmony = str(meta.get("harmony", "hard"))
        coda = str(meta.get("coda", "voiced"))

        single_post_fast_track = distinct_posts < 2
        if single_post_fast_track:
            single_post_count += 1
        else:
            multi_post_count += 1

        is_inflected = guard.is_inflected_native_variant(canon)
        in_guard = (canon in RESERVED_NATIVE_ROOTS) or is_inflected

        if canon in _GENUINE_LOANWORD_NOTES:
            classification = "genuine_loanword"
            loanword_count += 1
            note = _GENUINE_LOANWORD_NOTES[canon]
        elif in_guard or canon in _NATIVE_DIAGNOSTIC_NOTES:
            classification = "native_standard_or_inflected"
            native_count += 1
            note = _NATIVE_DIAGNOSTIC_NOTES.get(
                canon,
                "Blocked by hardened RegressionGuard native/inflected root check.",
            )
        else:
            classification = "unclassified_candidate"
            note = "Candidate not present in hardened guard; requires native speaker review."

        snippets = _collect_snippets_for_stem(canon, comments, limit=2)

        stem_entries.append(
            {
                "stem": canon,
                "promotion_rule": promotion_rule,
                "distinct_posts": distinct_posts,
                "occurrences": occurrences,
                "observed_affixes": observed_affixes,
                "harmony": harmony,
                "coda": coda,
                "single_post_fast_track": single_post_fast_track,
                "in_hardened_reserved_guard": in_guard,
                "inflected_native_variant": is_inflected,
                "preliminary_classification": classification,
                "linguistic_note": note,
                "context_snippets": snippets,
                "reviewer_verdict": "PENDING_NATIVE_REVIEW",
                "allowed_verdicts": list(ALLOWED_REVIEWER_VERDICTS),
                "reviewer_notes": "",
            }
        )

    audit: Dict[str, Any] = {
        "version": "1.0.0",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "lexicon_path": lexicon_path,
        "staged_dir": staged_dir,
        "total_stems": len(stem_entries),
        "single_post_fast_track_count": single_post_count,
        "multi_post_paradigm_count": multi_post_count,
        "native_or_inflected_count": native_count,
        "genuine_loanword_count": loanword_count,
        "stems": stem_entries,
    }

    if output_json_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_json_path)), exist_ok=True)
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(audit, f, ensure_ascii=False, indent=2)

    if output_md_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_md_path)), exist_ok=True)
        md_content = _render_markdown_worksheet(audit)
        with open(output_md_path, "w", encoding="utf-8") as f:
            f.write(md_content)

    return audit


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Track 1 native-speaker stem audit worksheet (JSON + Markdown)."
    )
    parser.add_argument("--lexicon", default="data/discovered_lexicon.json")
    parser.add_argument("--staged-dir", default="data/threads_staged")
    parser.add_argument("--output-json", default="data/native_speaker_stem_audit.json")
    parser.add_argument(
        "--output-md",
        default="docs/reports/2026-11-13-native-speaker-stem-audit.md",
    )
    args = parser.parse_args()
    audit = build_native_speaker_stem_audit(
        lexicon_path=args.lexicon,
        staged_dir=args.staged_dir,
        output_json_path=args.output_json,
        output_md_path=args.output_md,
    )
    print(
        f"Exported native-speaker stem audit: total={audit['total_stems']}, "
        f"single_post={audit['single_post_fast_track_count']}, "
        f"native_or_inflected={audit['native_or_inflected_count']}, "
        f"loanword={audit['genuine_loanword_count']}"
    )


if __name__ == "__main__":
    main()
