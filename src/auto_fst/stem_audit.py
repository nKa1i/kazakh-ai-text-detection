# -*- coding: utf-8 -*-
"""
src/auto_fst/stem_audit.py: Native-speaker stem audit exporter for Track 1 promoted roots.
Pairs each promoted root in discovered_lexicon*.json with verified staged context snippets,
hardened guard checks, and confirmed native-speaker verdicts (while defaulting unseen stems
to PENDING_NATIVE_REVIEW).
"""

from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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

CONFIRMED_NATIVE_SPEAKER_VERDICTS: Dict[str, Tuple[str, str]] = {
    # Track 1 v1 Confirmed Loanwords (2)
    "билет": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian-origin loanword ('билет', ticket); valid voiceless coda assimilation ('билет'+'-тер').",
    ),
    "официант": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian-origin loanword ('официант', waiter); valid voiceless coda assimilation ('официант'+'-тан').",
    ),
    # Track 1 v1 Confirmed Native False Positives (8)
    "қайнат": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh causative verb ('қайна'+'-т', to boil); false positive blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "жиіркеніш": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh stem ('жиіркеніш', disgust); false positive blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "мазақ": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh stem ('мазақ', mockery); false positive blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "қонақ": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh noun ('қонақ', guest); false positive blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "ниет": (
        "CONFIRMED_NATIVE",
        "Confirmed standard Kazakh noun ('ниет', intention); false positive blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "сөйлеу": (
        "CONFIRMED_NATIVE",
        "Confirmed inflected verbal-noun ('сөйле'+'-у') of native verb 'сөйле'; blocked by RESERVED_NATIVE_ROOTS and is_inflected_native_variant().",
    ),
    "сөйле": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh verb ('сөйле', speak); false positive blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "қалдыр": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh causative verb ('қал'+'-дыр'); blocked by RESERVED_NATIVE_ROOTS and is_inflected_native_variant().",
    ),
    # Track 1 v2 Pre-Hardening Confirmed Loanwords (8)
    "кассир": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian-origin loanword ('кассир', cashier); genuine social-media FST lexicon entry.",
    ),
    "клиент": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian-origin loanword ('клиент', client/customer); genuine social-media FST lexicon entry.",
    ),
    "клиенттер": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian loanword ('клиент'); pluralized surface variant prior to 2-stack chain normalization.",
    ),
    "лаваш": (
        "CONFIRMED_LOANWORD",
        "Confirmed culinary loanword ('лаваш', flatbread); genuine social-media FST lexicon entry.",
    ),
    "мастер": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian-origin loanword ('мастер', technician/stylist); genuine social-media FST lexicon entry.",
    ),
    "ресторан": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian-origin loanword ('ресторан', restaurant); genuine social-media FST lexicon entry.",
    ),
    "салат": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian-origin loanword ('салат', salad); genuine social-media FST lexicon entry.",
    ),
    "салон": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian-origin loanword ('салон', salon); genuine social-media FST lexicon entry.",
    ),
    # Track 1 v2 Pre-Hardening Confirmed Native / Clipped False Positives (37)
    "ала": (
        "CONFIRMED_NATIVE",
        "Confirmed inflected native Kazakh verb form ('ал'+'-а'); blocked by recursive suffix guard.",
    ),
    "алма": (
        "CONFIRMED_NATIVE",
        "Confirmed negated/nominalized native Kazakh stem ('ал'+'-ма' / apple); blocked by hardened native guard.",
    ),
    "алған": (
        "CONFIRMED_NATIVE",
        "Confirmed past-participle native Kazakh form ('ал'+'-ған'); blocked by recursive suffix guard.",
    ),
    "апат": (
        "CONFIRMED_NATIVE",
        "Confirmed standard Kazakh noun ('апат', disaster/accident); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "атақ": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh noun ('атақ', fame/title); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "болғ": (
        "CONFIRMED_NATIVE",
        "Confirmed clipped native participle pseudo-stem ('болғ-' from 'болған'/'болғысы'); blocked by clipped-stem guard.",
    ),
    "біреу": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh indefinite pronoun ('біреу', someone); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "дәм": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh noun ('дәм', taste); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "дәрігер": (
        "CONFIRMED_NATIVE",
        "Confirmed standard Kazakh noun ('дәрігер', doctor); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "есім": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh noun ('есім', name); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "жасау": (
        "CONFIRMED_NATIVE",
        "Confirmed inflected verbal-noun ('жаса'+'-у') of native verb 'жаса'; blocked by recursive suffix guard.",
    ),
    "жолдар": (
        "CONFIRMED_NATIVE",
        "Confirmed pluralized native Kazakh noun ('жол'+'-дар', roads); blocked by recursive suffix guard.",
    ),
    "жыл": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh noun ('жыл', year); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "жібер": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh verb ('жібер', send); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "жүр": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh verb ('жүр', walk/go); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "күту": (
        "CONFIRMED_NATIVE",
        "Confirmed inflected verbal-noun ('күт'+'-у') of native verb 'күт'; blocked by recursive suffix guard.",
    ),
    "күш": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh noun ('күш', strength/force); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "лайық": (
        "CONFIRMED_NATIVE",
        "Confirmed standard Kazakh adjective ('лайық', worthy/fitting); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "маңыз": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh stem ('маңыз', essence/importance); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "орналас": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh verb ('орналас', be located); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "орын": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh noun ('орын', place/seat); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "сияқ": (
        "CONFIRMED_NATIVE",
        "Confirmed clipped native pseudo-stem ('сияқ-' from 'сияқты', like/similar); blocked by clipped-stem recomposition guard.",
    ),
    "тамақ": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh noun ('тамақ', food); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "тапсырыс": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh noun ('тапсырыс', order); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "таң": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh noun/verb ('таң', dawn/surprise); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "түр": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh noun ('түр', type/appearance); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "шаш": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh noun/verb ('шаш', hair/scatter); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "шашым": (
        "CONFIRMED_NATIVE",
        "Confirmed possessive native noun ('шаш'+'-ым', my hair); blocked by recursive suffix guard.",
    ),
    "шеберлік": (
        "CONFIRMED_NATIVE",
        "Confirmed derived native Kazakh noun ('шебер'+'-лік', mastery); blocked by hardened native derivation guard.",
    ),
    "істе": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh verb ('істе', do/work); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "қажет": (
        "CONFIRMED_NATIVE",
        "Confirmed standard Kazakh modal/adjective ('қажет', necessary); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "қорқыныш": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh noun ('қорқыныш', fear); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "қыздар": (
        "CONFIRMED_NATIVE",
        "Confirmed pluralized native Kazakh noun ('қыз'+'-дар', girls); blocked by recursive suffix guard.",
    ),
    "қыс": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh noun/verb ('қыс', winter/squeeze); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    "үйрену": (
        "CONFIRMED_NATIVE",
        "Confirmed inflected verbal-noun ('үйрен'+'-у') of native verb 'үйрен'; blocked by recursive suffix guard.",
    ),
    "ұйық": (
        "CONFIRMED_NATIVE",
        "Confirmed clipped native pseudo-stem ('ұйық-' from 'ұйықта', sleep); blocked by clipped-stem recomposition guard.",
    ),
    "ұқып": (
        "CONFIRMED_NATIVE",
        "Confirmed native Kazakh root ('ұқып'/'ұқыпты', neat/careful); blocked by hardened RESERVED_NATIVE_ROOTS.",
    ),
    # Rescued Social-Media Loanwords (22)
    "адрес": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian-origin loanword ('адрес', address); rescued by Option A -сы/-сі 'с'-final disambiguation.",
    ),
    "лимонад": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian-origin loanword ('лимонад', lemonade); rescued by DEVOICED_LOAN_CODAS assimilation support.",
    ),
    "курьер": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian-origin loanword ('курьер', courier); genuine social-media FST lexicon entry.",
    ),
    "сервис": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian/international loanword ('сервис', service); preserved intact without -сі truncation.",
    ),
    "касса": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian-origin loanword ('касса', cash register); genuine vowel-final social-media loanword.",
    ),
    "бонус": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian/international loanword ('бонус', bonus); preserved intact without -сы truncation.",
    ),
    "донер": (
        "CONFIRMED_LOANWORD",
        "Confirmed culinary loanword ('донер', doner); genuine social-media FST lexicon entry.",
    ),
    "пицца": (
        "CONFIRMED_LOANWORD",
        "Confirmed international culinary loanword ('пицца', pizza); genuine vowel-final social-media loanword.",
    ),
    "кофе": (
        "CONFIRMED_LOANWORD",
        "Confirmed international loanword ('кофе', coffee); genuine vowel-final social-media loanword.",
    ),
    "суши": (
        "CONFIRMED_LOANWORD",
        "Confirmed international culinary loanword ('суши', sushi); genuine vowel-final social-media loanword.",
    ),
    "такси": (
        "CONFIRMED_LOANWORD",
        "Confirmed international loanword ('такси', taxi); genuine vowel-final social-media loanword.",
    ),
    "чек": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian-origin loanword ('чек', receipt); genuine social-media FST lexicon entry.",
    ),
    "пакет": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian-origin loanword ('пакет', bag/package); genuine social-media FST lexicon entry.",
    ),
    "меню": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian/international loanword ('меню', menu); genuine vowel-final social-media loanword.",
    ),
    "шеф": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian/international loanword ('шеф', chef/boss); genuine social-media FST lexicon entry.",
    ),
    "кафе": (
        "CONFIRMED_LOANWORD",
        "Confirmed international loanword ('кафе', cafe); genuine vowel-final social-media loanword.",
    ),
    "хостес": (
        "CONFIRMED_LOANWORD",
        "Confirmed hospitality loanword ('хостес', hostess); genuine social-media FST lexicon entry.",
    ),
    "админ": (
        "CONFIRMED_LOANWORD",
        "Confirmed social-media loanword clipping ('админ', admin); genuine social-media FST lexicon entry.",
    ),
    "администратор": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian-origin loanword ('администратор', administrator); genuine social-media FST lexicon entry.",
    ),
    "менеджер": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian/international loanword ('менеджер', manager); genuine social-media FST lexicon entry.",
    ),
    "бариста": (
        "CONFIRMED_LOANWORD",
        "Confirmed hospitality loanword ('бариста', barista); genuine vowel-final social-media loanword.",
    ),
    "терминал": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian/international loanword ('терминал', terminal); genuine social-media FST lexicon entry.",
    ),
    "барбершоп": (
        "CONFIRMED_LOANWORD",
        "Confirmed English/Russian-origin loanword ('барбершоп', barbershop); observed in 2GIS reviews ('барбершопта', 'барбершопқа').",
    ),
    "заказ": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian-origin loanword ('заказ', order); genuine social-media FST lexicon entry ('заказда', 'заказды').",
    ),
    "пост": (
        "CONFIRMED_LOANWORD",
        "Confirmed Russian/social-media loanword ('пост', post); genuine social-media FST lexicon entry ('посттағы', 'посттың').",
    ),
    "стил": (
        "CONFIRMED_LOANWORD",
        "Confirmed assimilated stem of Russian/international loanword ('стиль', style); Kazakh drops trailing soft sign 'ь' before vowel-initial suffixes ('стилімді', 'стилі'), analogous to 'сеть'/'сет'.",
    ),
}


def _strip_emojis(text: str) -> str:
    """Remove decorative emojis and collapse redundant whitespace."""
    cleaned = EMOJI_RE.sub("", text or "")
    return " ".join(cleaned.split())


def _get_git_common_root() -> Optional[str]:
    """Return the main repository root via `git rev-parse --git-common-dir`, if available."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=_PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception:
        proc = None

    if proc is not None and proc.returncode == 0:
        common_raw = proc.stdout.strip()
        if common_raw:
            common_abs = os.path.abspath(
                common_raw if os.path.isabs(common_raw) else os.path.join(_PROJECT_ROOT, common_raw)
            )
            norm_common = os.path.normpath(common_abs)
            if os.path.basename(norm_common) == ".git":
                return os.path.dirname(norm_common)
            return norm_common

    parent_dir = os.path.dirname(_PROJECT_ROOT)
    if os.path.basename(parent_dir) == ".worktrees":
        return os.path.dirname(parent_dir)
    return None


def _rel_if_under(abs_path: str, base_dir: Optional[str]) -> Optional[str]:
    """Return forward-slash relative path if `abs_path` lies inside `base_dir`."""
    if not base_dir:
        return None
    try:
        target = os.path.abspath(abs_path)
        base = os.path.abspath(base_dir)
        if os.path.commonpath([os.path.normcase(target), os.path.normcase(base)]) == os.path.normcase(base):
            rel = os.path.relpath(target, base).replace("\\", "/")
            return "." if rel == "." else rel
    except ValueError:
        return None
    return None


def _resolve_input_path(raw_path: str) -> str:
    """
    Resolve an input file or directory across the current worktree and main git common root,
    allowing untracked corpora (such as `data/threads_staged`) in the main repo root to load
    seamlessly inside isolated git worktrees.
    """
    if not raw_path:
        return ""

    common_root = _get_git_common_root()

    if os.path.isabs(raw_path):
        abs_raw = os.path.abspath(raw_path)
        if os.path.exists(abs_raw):
            return abs_raw
        rel = _rel_if_under(abs_raw, _PROJECT_ROOT)
        if rel and common_root:
            common_cand = os.path.abspath(os.path.join(common_root, rel))
            if os.path.exists(common_cand):
                return common_cand
        return abs_raw

    cwd_cand = os.path.abspath(raw_path)
    if os.path.exists(cwd_cand):
        return cwd_cand

    proj_cand = os.path.abspath(os.path.join(_PROJECT_ROOT, raw_path))
    if os.path.exists(proj_cand):
        return proj_cand

    if common_root:
        common_cand = os.path.abspath(os.path.join(common_root, raw_path))
        if os.path.exists(common_cand):
            return common_cand

    return proj_cand


def _to_repo_relative_display(raw_path: str) -> str:
    """Normalize a path to a clean forward-slash repo-relative display string without machine prefixes."""
    if not raw_path:
        return ""

    abs_cand = os.path.abspath(raw_path) if os.path.isabs(raw_path) else os.path.abspath(
        raw_path if os.path.exists(raw_path) else os.path.join(_PROJECT_ROOT, raw_path)
    )

    rel = _rel_if_under(abs_cand, _PROJECT_ROOT)
    if rel is not None:
        return rel

    common_root = _get_git_common_root()
    rel_common = _rel_if_under(abs_cand, common_root)
    if rel_common is not None:
        return rel_common

    if not os.path.isabs(raw_path):
        return raw_path.replace("\\", "/")
    return os.path.basename(abs_cand)


def _extract_raw_batch_items(payload: Any) -> List[Tuple[Dict[str, Any], str]]:
    """Extract `(record_dict, parent_post_id)` pairs across `items`, `comments`, and `posts` schemas."""
    extracted: List[Tuple[Dict[str, Any], str]] = []
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                extracted.append((item, ""))
        return extracted
    if not isinstance(payload, dict):
        return extracted

    for key in ("items", "comments"):
        container = payload.get(key)
        if isinstance(container, list):
            for item in container:
                if isinstance(item, dict):
                    extracted.append((item, ""))

    posts = payload.get("posts")
    if isinstance(posts, list):
        for post_obj in posts:
            if not isinstance(post_obj, dict):
                continue
            parent_pid = str(
                post_obj.get("post_id")
                or post_obj.get("root_post_id")
                or post_obj.get("id")
                or ""
            ).strip()
            nested_found = False
            for nested_key in ("comments", "items"):
                nested = post_obj.get(nested_key)
                if isinstance(nested, list):
                    nested_found = True
                    for child in nested:
                        if isinstance(child, dict):
                            extracted.append((child, parent_pid))
            if not nested_found:
                extracted.append((post_obj, parent_pid))

    return extracted


def _load_all_staged_records(staged_dir: str) -> List[Dict[str, Any]]:
    """
    Load verified, non-discarded records from staged JSON files across both
    `data/threads_staged` and `data/social_staged_v2` (including `items`, `comments`,
    and nested `posts` schemas), guaranteeing non-empty `batch_id`, `comment_id`,
    and `post_id` values.
    """
    resolved_dir = _resolve_input_path(staged_dir)
    if not resolved_dir or not os.path.isdir(resolved_dir):
        return []

    comments: List[Dict[str, Any]] = []
    for path in sorted(glob.glob(os.path.join(resolved_dir, "*.json"))):
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception:
            continue

        default_batch_id = os.path.splitext(os.path.basename(path))[0]
        if isinstance(payload, dict):
            if "verified" in payload and not payload.get("verified"):
                continue
            file_batch_id = str(payload.get("batch_id") or default_batch_id).strip() or default_batch_id
        elif isinstance(payload, list):
            file_batch_id = default_batch_id
        else:
            continue

        for idx, (item, parent_post_id) in enumerate(_extract_raw_batch_items(payload)):
            if item.get("discarded"):
                continue
            if "verified" in item and not item.get("verified"):
                continue
            raw_text = str(
                item.get("text_anonymized") or item.get("text") or item.get("body") or ""
            ).strip()
            clean_text = _strip_emojis(raw_text)
            if not clean_text:
                continue

            rec_batch_id = (
                str(item.get("batch_id") or file_batch_id or default_batch_id).strip()
                or default_batch_id
            )
            rec_post_id = str(
                item.get("post_id")
                or item.get("root_post_id")
                or parent_post_id
                or item.get("thread_id")
                or ""
            ).strip()
            rec_comment_id = str(item.get("comment_id") or item.get("id") or "").strip()
            if not rec_comment_id:
                rec_comment_id = f"{rec_batch_id}_item_{idx}"
            if not rec_post_id:
                rec_post_id = rec_comment_id

            tokens = [t.lower() for t in _TOKEN_RE.findall(clean_text)]
            comments.append(
                {
                    "batch_id": rec_batch_id,
                    "comment_id": rec_comment_id,
                    "post_id": rec_post_id,
                    "text": clean_text,
                    "tokens": tokens,
                }
            )
    return comments


def _load_verified_staged_comments(staged_dir: str) -> List[Dict[str, Any]]:
    """Backwards-compatible alias for `_load_all_staged_records`."""
    return _load_all_staged_records(staged_dir)


def _load_buffer_candidates(buffer_path: Optional[str]) -> Dict[str, Any]:
    """Load optional sentinel candidate buffer metadata for snippet fallback/context."""
    if not buffer_path:
        return {}
    resolved = _resolve_input_path(buffer_path)
    if not resolved or not os.path.isfile(resolved):
        return {}
    try:
        with open(resolved, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}
    candidates = payload.get("candidates", {})
    return candidates if isinstance(candidates, dict) else {}


def _analyze_buffer_candidates(
    buffer_path: Optional[str],
    guard: RegressionGuard,
    apply_confirmed_verdicts: bool,
    top_n: int = 15,
) -> Dict[str, Any]:
    """Inspect candidate buffer entries against RegressionGuard and summarize top pending stems."""
    raw_candidates = _load_buffer_candidates(buffer_path)
    analyzed_entries: List[Dict[str, Any]] = []
    candidates_by_stem: Dict[str, Dict[str, Any]] = {}
    native_leak_count = 0

    for raw_stem, meta in raw_candidates.items():
        if not isinstance(meta, dict):
            meta = {}
        canon = str(raw_stem).strip().lower()
        if not canon:
            continue
        posts = [str(p).strip() for p in meta.get("posts", []) if str(p).strip()]
        distinct_posts = len(set(posts))
        count = int(meta.get("count", distinct_posts))
        affixes = sorted({str(a).strip() for a in meta.get("affixes", []) if str(a).strip()})

        peeled_arg: Optional[List[str]]
        if len(affixes) == 1:
            peeled_arg = affixes
        else:
            matched_sfx = next(
                (sfx for sfx in affixes if guard.is_inflected_native_variant(canon, peeled_suffixes=[sfx])),
                None,
            )
            peeled_arg = [matched_sfx] if matched_sfx is not None else None

        guard_blocked = guard.is_reserved_native(canon) or guard.is_inflected_native_variant(
            canon,
            peeled_suffixes=peeled_arg,
        )
        if guard_blocked:
            native_leak_count += 1

        confirmed = CONFIRMED_NATIVE_SPEAKER_VERDICTS.get(canon)
        verdict = (
            confirmed[0]
            if (apply_confirmed_verdicts and confirmed is not None)
            else "PENDING_NATIVE_REVIEW"
        )

        entry_summary = {
            "stem": canon,
            "distinct_posts": distinct_posts,
            "count": count,
            "affixes": affixes,
            "harmony": str(meta.get("harmony", "hard")),
            "coda": str(meta.get("coda", "voiced")),
            "guard_blocked": guard_blocked,
            "reviewer_verdict": verdict,
        }
        analyzed_entries.append(entry_summary)
        candidates_by_stem[canon] = {
            **entry_summary,
            "posts": posts,
        }

    analyzed_entries.sort(key=lambda e: (-e["distinct_posts"], -e["count"], e["stem"]))

    return {
        "pending_buffer_candidates_count": len(analyzed_entries),
        "buffer_native_leak_count": native_leak_count,
        "top_pending_candidates": analyzed_entries[:top_n],
        "candidates_by_stem": candidates_by_stem,
    }


def _preliminary_classification_and_note(
    canon: str,
    in_guard: bool,
) -> Tuple[str, str]:
    """
    Determine preliminary classification and linguistic note aligned with
    `RegressionGuard` and `CONFIRMED_NATIVE_SPEAKER_VERDICTS`. Only truly unseen
    stems are labeled as requiring native-speaker verification.
    """
    if canon in _GENUINE_LOANWORD_NOTES:
        return "genuine_loanword", _GENUINE_LOANWORD_NOTES[canon]
    if in_guard or canon in _NATIVE_DIAGNOSTIC_NOTES:
        return (
            "native_standard_or_inflected",
            _NATIVE_DIAGNOSTIC_NOTES.get(
                canon,
                "Blocked by hardened RegressionGuard native/inflected root check.",
            ),
        )

    confirmed_entry = CONFIRMED_NATIVE_SPEAKER_VERDICTS.get(canon)
    if confirmed_entry is not None:
        verdict, confirmed_note = confirmed_entry
        if verdict == "CONFIRMED_LOANWORD":
            return "genuine_loanword", confirmed_note
        if verdict == "CONFIRMED_NATIVE":
            return "native_standard_or_inflected", confirmed_note

    return (
        "unclassified_candidate",
        "Candidate not present in hardened guard or confirmed verdict table; requires native-speaker verification.",
    )


_STEM_VOICING_MAP: Dict[str, str] = {
    "қ": "ғ",
    "к": "г",
    "п": "б",
}


def _collect_snippets_for_stem(
    stem: str,
    comments: List[Dict[str, Any]],
    limit: int = 2,
    preferred_post_ids: Optional[Set[str]] = None,
) -> List[Dict[str, str]]:
    """
    Collect up to `limit` unique verified context snippets matching `stem`
    (or its voiced stem-final alternation `қ->ғ`, `к->г`, `п->б` for stems >= 3 chars).
    `preferred_post_ids` prioritizes matching comments from those posts first,
    without ever falling back to unrelated comments that lack the stem.
    """
    stem_lower = stem.strip().lower()
    if not stem_lower:
        return []

    prefixes = [stem_lower]
    if len(stem_lower) >= 3 and stem_lower[-1] in _STEM_VOICING_MAP:
        prefixes.append(stem_lower[:-1] + _STEM_VOICING_MAP[stem_lower[-1]])

    snippets: List[Dict[str, str]] = []
    seen_texts: Set[str] = set()

    def _matches_tokens(tokens: Sequence[str]) -> bool:
        return any(tok.startswith(prefix) for tok in tokens for prefix in prefixes)

    def _append_comment(c: Dict[str, Any]) -> None:
        seen_texts.add(c["text"])
        snippets.append(
            {
                "batch_id": c["batch_id"],
                "comment_id": c["comment_id"],
                "post_id": c["post_id"],
                "text": c["text"],
            }
        )

    if preferred_post_ids:
        for c in comments:
            if c["text"] in seen_texts or c["post_id"] not in preferred_post_ids:
                continue
            if _matches_tokens(c["tokens"]):
                _append_comment(c)
                if len(snippets) >= limit:
                    return snippets

    for c in comments:
        if c["text"] in seen_texts:
            continue
        if _matches_tokens(c["tokens"]):
            _append_comment(c)
            if len(snippets) >= limit:
                return snippets

    return snippets


def _render_markdown_worksheet(audit: Dict[str, Any]) -> str:
    """Render clean, zero-emoji Markdown worksheet for native-speaker verification."""
    lines: List[str] = [
        "# Track 1 Native-Speaker Stem Audit Worksheet",
        "",
        f"- Generated at: `{audit['generated_at']}`",
        f"- Lexicon source: `{audit['lexicon_path']}`",
        f"- Staged corpus: `{audit['staged_dir']}`",
    ]
    if audit.get("buffer_path"):
        lines.append(f"- Candidate buffer: `{audit['buffer_path']}`")
        lines.append(f"- Pending buffer candidates: **{audit.get('pending_buffer_candidates_count', 0)}**")
        lines.append(
            f"- Buffer native leak count (guard-blocked): **{audit.get('buffer_native_leak_count', 0)}**"
        )
    lines.extend(
        [
            f"- Total promoted stems: **{audit['total_stems']}**",
            f"- Single-post fast-tracked stems (`distinct_posts < 2`): **{audit['single_post_fast_track_count']}**",
            f"- Multi-post paradigm stems (`distinct_posts >= 2`): **{audit['multi_post_paradigm_count']}**",
            f"- Preliminary native/inflected stems: **{audit['native_or_inflected_count']}**",
            f"- Preliminary genuine loanword stems: **{audit['genuine_loanword_count']}**",
            f"- Confirmed Loanwords: **{audit['confirmed_loanword']}**",
            f"- Confirmed Native False Positives: **{audit['confirmed_native_false_positive']}**",
            f"- Pending Native Review: **{audit['pending_native_review']}**",
            "",
            "## Review Instructions",
            "",
        ]
    )
    if audit["pending_native_review"] == 0 and audit["total_stems"] > 0:
        lines.append(
            "All promoted stems below carry confirmed native-speaker verdicts "
            "(`CONFIRMED_LOANWORD` or `CONFIRMED_NATIVE`; allowed values: "
            "`PENDING_NATIVE_REVIEW`, `CONFIRMED_NATIVE`, `CONFIRMED_LOANWORD`)."
        )
    else:
        lines.append(
            "Unreviewed entries default to `reviewer_verdict: PENDING_NATIVE_REVIEW`. "
            "A native Kazakh reviewer should inspect each stem and its observed verified "
            "social context snippets and assign one of: "
            "`PENDING_NATIVE_REVIEW`, `CONFIRMED_NATIVE`, `CONFIRMED_LOANWORD`."
        )

    lines.extend(
        [
            "",
            "## Summary Table",
            "",
            "| Stem | Rule | Posts | Occurrences | Affixes | Preliminary Classification | Guard Blocked | Reviewer Verdict |",
            "| --- | --- | ---: | ---: | --- | --- | --- | --- |",
        ]
    )

    for entry in audit["stems"]:
        affixes_str = ", ".join(entry["observed_affixes"]) if entry["observed_affixes"] else "-"
        guard_flag = "Yes" if entry["in_hardened_reserved_guard"] else "No"
        lines.append(
            f"| `{entry['stem']}` | `{entry['promotion_rule']}` | "
            f"{entry['distinct_posts']} | {entry['occurrences']} | `{affixes_str}` | "
            f"`{entry['preliminary_classification']}` | {guard_flag} | `{entry['reviewer_verdict']}` |"
        )

    top_pending = audit.get("top_pending_candidates") or []
    if top_pending:
        lines.extend(
            [
                "",
                "## Top Pending Buffer Candidates",
                "",
                "| Stem | Posts | Occurrences | Affixes | Guard Blocked | Reviewer Verdict |",
                "| --- | ---: | ---: | --- | --- | --- |",
            ]
        )
        for cand in top_pending:
            affixes_str = ", ".join(cand["affixes"]) if cand["affixes"] else "-"
            guard_flag = "Yes" if cand["guard_blocked"] else "No"
            lines.append(
                f"| `{cand['stem']}` | {cand['distinct_posts']} | {cand['count']} | "
                f"`{affixes_str}` | {guard_flag} | `{cand['reviewer_verdict']}` |"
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
        lines.append(f"- Reviewer notes: {entry['reviewer_notes'] or 'None recorded.'}")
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
    buffer_path: Optional[str] = None,
    apply_confirmed_verdicts: bool = False,
) -> Dict[str, Any]:
    """
    Build a structured native-speaker audit worksheet for all stems in `lexicon_path`,
    pairing each stem with up to 2 verified context snippets from `staged_dir` and
    hardened guard status. Keeps `reviewer_verdict` as `PENDING_NATIVE_REVIEW` unless
    `apply_confirmed_verdicts=True` is requested (used by `export_stem_audit` and CLI).
    """
    resolved_lexicon = _resolve_input_path(lexicon_path)
    with open(resolved_lexicon, "r", encoding="utf-8") as f:
        lex_payload = json.load(f)

    roots_dict: Dict[str, Any] = (
        lex_payload.get("roots", lex_payload) if isinstance(lex_payload, dict) else {}
    )
    comments = _load_all_staged_records(staged_dir)
    guard = RegressionGuard()
    buffer_audit = (
        _analyze_buffer_candidates(buffer_path, guard, apply_confirmed_verdicts)
        if buffer_path
        else None
    )
    buffer_candidates = buffer_audit["candidates_by_stem"] if buffer_audit else {}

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

        classification, note = _preliminary_classification_and_note(canon, in_guard)
        if classification == "genuine_loanword":
            loanword_count += 1
        elif classification == "native_standard_or_inflected":
            native_count += 1

        buf_entry = buffer_candidates.get(canon)
        preferred_posts: Optional[Set[str]] = None
        if isinstance(buf_entry, dict):
            posts_list = buf_entry.get("posts") or []
            preferred_posts = {str(p) for p in posts_list if p}
            buf_affix_list = [str(a) for a in (buf_entry.get("affixes") or []) if str(a).strip()]
            for a in buf_affix_list:
                if a not in observed_affixes:
                    observed_affixes.append(a)
            buf_affixes = ", ".join(buf_affix_list) or "-"
            note = (
                f"{note} [Buffer metadata: count={buf_entry.get('count', 0)}, "
                f"distinct_posts={buf_entry.get('distinct_posts', 0)}, affixes={buf_affixes}]"
            )

        snippets = _collect_snippets_for_stem(
            canon,
            comments,
            limit=2,
            preferred_post_ids=preferred_posts,
        )

        confirmed_entry = CONFIRMED_NATIVE_SPEAKER_VERDICTS.get(canon)
        if apply_confirmed_verdicts and confirmed_entry is not None:
            reviewer_verdict, reviewer_notes = confirmed_entry
        else:
            reviewer_verdict = "PENDING_NATIVE_REVIEW"
            reviewer_notes = ""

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
                "reviewer_verdict": reviewer_verdict,
                "allowed_verdicts": list(ALLOWED_REVIEWER_VERDICTS),
                "reviewer_notes": reviewer_notes,
            }
        )

    confirmed_loanword_count = sum(
        1 for entry in stem_entries if entry["reviewer_verdict"] == "CONFIRMED_LOANWORD"
    )
    confirmed_native_fp_count = sum(
        1 for entry in stem_entries if entry["reviewer_verdict"] == "CONFIRMED_NATIVE"
    )
    pending_review_count = sum(
        1 for entry in stem_entries if entry["reviewer_verdict"] == "PENDING_NATIVE_REVIEW"
    )

    audit: Dict[str, Any] = {
        "version": "1.0.0",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "lexicon_path": _to_repo_relative_display(lexicon_path),
        "staged_dir": _to_repo_relative_display(staged_dir),
        "total_stems": len(stem_entries),
        "single_post_fast_track_count": single_post_count,
        "multi_post_paradigm_count": multi_post_count,
        "native_or_inflected_count": native_count,
        "genuine_loanword_count": loanword_count,
        "confirmed_loanword": confirmed_loanword_count,
        "confirmed_native_false_positive": confirmed_native_fp_count,
        "pending_native_review": pending_review_count,
        "stems": stem_entries,
    }
    if buffer_path and buffer_audit is not None:
        audit["buffer_path"] = _to_repo_relative_display(buffer_path)
        audit["pending_buffer_candidates_count"] = buffer_audit["pending_buffer_candidates_count"]
        audit["buffer_native_leak_count"] = buffer_audit["buffer_native_leak_count"]
        audit["top_pending_candidates"] = buffer_audit["top_pending_candidates"]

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


def export_stem_audit(
    lexicon_path: str = "data/discovered_lexicon.json",
    staged_dir: str = "data/threads_staged",
    buffer_path: Optional[str] = None,
    json_out_path: str = "data/native_speaker_stem_audit.json",
    md_out_path: str = "docs/reports/2026-11-13-native-speaker-stem-audit.md",
    apply_confirmed_verdicts: bool = True,
) -> Dict[str, Any]:
    """
    Export Track 1 stem audit JSON and Markdown artifacts with confirmed native-speaker
    verdicts (`CONFIRMED_NATIVE_SPEAKER_VERDICTS`) applied by default and unseen stems
    preserved as `PENDING_NATIVE_REVIEW`.
    """
    return build_native_speaker_stem_audit(
        lexicon_path=lexicon_path,
        staged_dir=staged_dir,
        output_json_path=json_out_path,
        output_md_path=md_out_path,
        buffer_path=buffer_path,
        apply_confirmed_verdicts=apply_confirmed_verdicts,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export Track 1 native-speaker stem audit worksheet (JSON + Markdown)."
    )
    parser.add_argument("--lexicon", default="data/discovered_lexicon.json")
    parser.add_argument("--staged-dir", default="data/threads_staged")
    parser.add_argument("--buffer", default=None)
    parser.add_argument(
        "--json-out",
        "--output-json",
        dest="json_out",
        default="data/native_speaker_stem_audit.json",
    )
    parser.add_argument(
        "--md-out",
        "--output-md",
        dest="md_out",
        default="docs/reports/2026-11-13-native-speaker-stem-audit.md",
    )
    args = parser.parse_args(argv)
    audit = export_stem_audit(
        lexicon_path=args.lexicon,
        staged_dir=args.staged_dir,
        buffer_path=args.buffer,
        json_out_path=args.json_out,
        md_out_path=args.md_out,
    )
    print(
        f"Exported native-speaker stem audit: total={audit['total_stems']}, "
        f"confirmed_loanword={audit['confirmed_loanword']}, "
        f"confirmed_native_false_positive={audit['confirmed_native_false_positive']}, "
        f"pending_native_review={audit['pending_native_review']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
