# -*- coding: utf-8 -*-
"""
scripts/build_native_stoplist.py: Pre-2022 corpus-backed Kazakh native root
auditor and stop-list builder.

Reads ONLY pre-2022 reference corpora (`data/raw_corpora_cache/leipzig.csv` and
`data/raw_corpora_cache/kazakh_books.csv`) with a hard path/hash guard that
rejects evaluation holdouts (`kazai_bench_v2_test.csv` and
`kazai_bench_v2_cross_domain.json`).
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# Ensure large book passages in kazakh_books.csv do not trigger CSV field limits
csv.field_size_limit(10 * 1024 * 1024)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.auto_fst.guard import RESERVED_NATIVE_ROOTS

try:
    from fst_analyzer import COMMON_LOANWORD_ROOTS
except Exception:
    COMMON_LOANWORD_ROOTS = set()

FORBIDDEN_EVAL_BASENAMES: Set[str] = {
    "kazai_bench_v2_test.csv",
    "kazai_bench_v2_cross_domain.json",
}

DEFAULT_CORPORA: Tuple[str, ...] = (
    os.path.join("data", "raw_corpora_cache", "leipzig.csv"),
    os.path.join("data", "raw_corpora_cache", "kazakh_books.csv"),
)

# Roots whose `<root> + т` would collide with established loanwords (`биле+т`, `сала+т`).
CAUSATIVE_T_COLLISION_EXCLUSIONS: Set[str] = {"биле", "сала", "клиен", "официан", "паке"}

_KAZ_TOKEN_RE = re.compile(r"[а-яёәіңғүұқөһ]+")
_KAZ_VOWELS = frozenset("аоұыяёәөүіеэию")

_CONFIRMED_LOANWORDS: Set[str] = {
    "билет", "официант", "кассир", "клиент", "лаваш", "мастер", "ресторан",
    "салат", "салон", "адрес", "лимонад", "курьер", "сервис", "касса",
    "бонус", "донер", "пицца", "кофе", "суши", "такси", "чек", "пакет",
    "меню", "шеф", "кафе", "хостес", "администратор", "менеджер", "бариста",
    "терминал", "бармен", "бургер", "вайб", "чилл", "донат", "краш", "кринж",
    "торт", "сайт",
}


def _resolve_main_repo_root(project_root: str = PROJECT_ROOT) -> str:
    """
    Resolve the main repository root (parent of `git rev-parse --git-common-dir`),
    supporting execution inside isolated `.worktrees/<name>` directories.
    """
    real_project = os.path.realpath(project_root)
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=real_project,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            common_git_dir = os.path.realpath(os.path.join(real_project, out))
            parent = os.path.dirname(common_git_dir)
            if os.path.isdir(parent):
                return parent
    except Exception:
        pass

    parent_dir = os.path.dirname(real_project)
    if os.path.basename(parent_dir) == ".worktrees":
        grandparent = os.path.dirname(parent_dir)
        if os.path.isdir(grandparent):
            return grandparent
    return real_project


def resolve_default_corpora(project_root: str = PROJECT_ROOT) -> List[str]:
    """
    Resolve default pre-2022 corpus paths locally first, falling back to the
    main repository common root when running inside a git worktree.
    """
    main_root = _resolve_main_repo_root(project_root)
    resolved: List[str] = []
    for rel_path in DEFAULT_CORPORA:
        local_candidate = os.path.join(project_root, rel_path)
        if os.path.isfile(local_candidate):
            resolved.append(local_candidate)
            continue
        main_candidate = os.path.join(main_root, rel_path)
        if os.path.isfile(main_candidate):
            resolved.append(main_candidate)
            continue
        resolved.append(local_candidate)
    return resolved


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def validate_source_isolation(
    input_paths: Sequence[str],
    project_root: str = PROJECT_ROOT,
) -> None:
    """
    Raises ValueError if any input path matches or has the identical SHA256
    content of a forbidden evaluation benchmark file in either the local
    project root or the main repository common root.
    """
    candidate_roots = [os.path.realpath(project_root)]
    main_root = _resolve_main_repo_root(project_root)
    if main_root not in candidate_roots:
        candidate_roots.append(main_root)

    forbidden_resolved: Set[str] = set()
    forbidden_hashes: Dict[str, str] = {}
    for root in candidate_roots:
        for fname in FORBIDDEN_EVAL_BASENAMES:
            fpath = os.path.realpath(os.path.join(root, "data", fname))
            forbidden_resolved.add(os.path.normcase(fpath))
            if os.path.isfile(fpath):
                forbidden_hashes[_file_sha256(fpath)] = fname

    for raw_path in input_paths:
        base = os.path.basename(raw_path).lower()
        if base in FORBIDDEN_EVAL_BASENAMES:
            raise ValueError(f"Source isolation violation: forbidden holdout filename '{raw_path}'")

        paths_to_check = [os.path.realpath(raw_path)]
        if not os.path.isabs(raw_path):
            for root in candidate_roots:
                paths_to_check.append(os.path.realpath(os.path.join(root, raw_path)))

        for resolved_path in paths_to_check:
            if os.path.normcase(resolved_path) in forbidden_resolved:
                raise ValueError(f"Source isolation violation: forbidden holdout path '{raw_path}'")

        existing_file: Optional[str] = next((p for p in paths_to_check if os.path.isfile(p)), None)
        if existing_file is not None:
            digest = _file_sha256(existing_file)
            if digest in forbidden_hashes:
                raise ValueError(
                    f"Source isolation violation: '{raw_path}' matches SHA256 of '{forbidden_hashes[digest]}'"
                )


def _is_kazakh_row(row: Dict[str, Any]) -> bool:
    lang = str(row.get("predicted_language", "") or "").strip().lower()
    has_kaz = str(row.get("contains_kaz_symbols", "") or "").strip().lower()
    is_kaz_lang = lang.startswith("kk") or lang.startswith("kaz")
    if lang and not is_kaz_lang:
        return False
    if has_kaz in {"false", "0", "no"} and not is_kaz_lang:
        return False
    return True


def _format_source_label(path: str, project_root: str, main_root: str) -> str:
    real_path = os.path.realpath(path)
    for root in (os.path.realpath(project_root), os.path.realpath(main_root)):
        try:
            if os.path.commonpath([real_path, root]) == root:
                return os.path.relpath(real_path, root).replace("\\", "/")
        except ValueError:
            continue
    return os.path.relpath(path, project_root).replace("\\", "/")


def extract_pre2022_native_candidates(
    input_paths: Sequence[str],
    min_freq: int = 5,
    top_k: int = 500,
    project_root: str = PROJECT_ROOT,
) -> Dict[str, Any]:
    """
    Scans pre-2022 CSV corpora (`text,predicted_language,contains_kaz_symbols,id`)
    and counts Kazakh surface/stem frequencies after loanword filtering.
    """
    csv.field_size_limit(10 * 1024 * 1024)
    validate_source_isolation(input_paths, project_root=project_root)

    main_root = _resolve_main_repo_root(project_root)
    known_loans = {w.lower() for w in COMMON_LOANWORD_ROOTS} | _CONFIRMED_LOANWORDS

    rows_scanned = 0
    rows_kept = 0
    token_counts: Counter = Counter()
    doc_freq: Counter = Counter()

    for path in input_paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Pre-2022 corpus file not found: {path}")
        with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows_scanned += 1
                if not _is_kazakh_row(row):
                    continue
                text = str(row.get("text", "") or "").lower()
                if not text:
                    continue
                rows_kept += 1
                tokens = _KAZ_TOKEN_RE.findall(text)
                seen_in_doc: Set[str] = set()
                for tok in tokens:
                    if len(tok) < 3:
                        continue
                    if not any(ch in _KAZ_VOWELS for ch in tok):
                        continue
                    if tok in known_loans or tok in CAUSATIVE_T_COLLISION_EXCLUSIONS:
                        continue
                    if (tok + "т") in known_loans:
                        continue
                    token_counts[tok] += 1
                    if tok not in seen_in_doc:
                        seen_in_doc.add(tok)
                        doc_freq[tok] += 1

    frequent = [
        {"token": tok, "count": cnt, "doc_freq": doc_freq[tok]}
        for tok, cnt in token_counts.most_common()
        if cnt >= min_freq
    ][:top_k]

    reserved_lower = {r.lower() for r in RESERVED_NATIVE_ROOTS}
    uncovered_frequent = [item for item in frequent if item["token"] not in reserved_lower]

    return {
        "sources": [_format_source_label(p, project_root, main_root) for p in input_paths],
        "rows_scanned": rows_scanned,
        "rows_kept": rows_kept,
        "reserved_native_roots_count": len(reserved_lower),
        "frequent_token_count": len(frequent),
        "uncovered_top_tokens": uncovered_frequent[:100],
        "top_tokens": frequent[:100],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit pre-2022 Kazakh corpora for native stop-list coverage."
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=resolve_default_corpora(PROJECT_ROOT),
        help="Pre-2022 CSV corpus paths (default: leipzig.csv + kazakh_books.csv).",
    )
    parser.add_argument("--min-freq", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=500)
    parser.add_argument(
        "--output-json",
        default=os.path.join(PROJECT_ROOT, "data", "native_stoplist_audit.json"),
    )
    args = parser.parse_args(argv)

    result = extract_pre2022_native_candidates(
        input_paths=args.inputs,
        min_freq=args.min_freq,
        top_k=args.top_k,
        project_root=PROJECT_ROOT,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(
        f"Scanned {result['rows_scanned']} rows ({result['rows_kept']} Kazakh); "
        f"RESERVED_NATIVE_ROOTS={result['reserved_native_roots_count']}; "
        f"wrote {args.output_json}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
