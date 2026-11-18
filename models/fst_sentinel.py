# -*- coding: utf-8 -*-
"""
models/fst_sentinel.py: Auto-FST Sentinel and continuous morphological lexicon induction engine.
Scans verified human social comments, extracts novel roots via affix peeling and morphophonological checks,
persists cross-run candidate buffers, and promotes validated roots to DynamicFSTOverlay while rejecting AI spam.
"""

from __future__ import annotations

import datetime
import glob
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

# Ensure project root is on sys.path
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.auto_fst.overlay import DynamicFSTOverlay
from src.auto_fst.inducer import AutoFSTInducer, InductionResult
from src.auto_fst.phonology import MorphophonologicalRestorer
from src.auto_fst.guard import RegressionGuard
from models.document_detector import ONNXDualStreamDetector


VOICELESS_CODAS = set("пфкқтсшщхцч")
DEVOICED_LOAN_CODAS = set("бвгд")
VOICED_ONSET_CONFLICTS = set("дгғблм")
STRICT_VOICELESS_ASSIMILATION_ONSETS = set("тқкп")


def passes_coda_assimilation(stem: str, suffix: str) -> bool:
    """
    Verifies that stem coda and affix onset satisfy Kazakh assimilation rules.

    Args:
        stem: Candidate root stem string.
        suffix: Extracted suffix string (e.g. '-дан', 'ден', '-тық').

    Returns:
        True if the combination satisfies phonotactic assimilation, False otherwise.
    """
    if not stem or not suffix:
        return True

    last_char = stem[-1].lower()
    suffix_clean = suffix.lstrip("-")
    if not suffix_clean:
        return True
    first_char = suffix_clean[0].lower()

    # If stem ends in voiceless consonant or devoiced loanword stop (б, в, г, д):
    if last_char in VOICELESS_CODAS or last_char in DEVOICED_LOAN_CODAS:
        # Suffix cannot begin with voiced consonant when voiceless variant exists
        if first_char in VOICED_ONSET_CONFLICTS:
            return False
    else:
        # If stem ends in vowel or voiced consonant:
        # Suffix starting with 'т' (e.g. -тан/-тен, -тық/-тік, -тау/-теу) is invalid
        if first_char == "т" and suffix_clean in {"тан", "тен", "тық", "тік", "тау", "теу"}:
            return False

    return True


def passes_morphophonological_promotion(
    stem: str,
    entry: Dict[str, Any],
    min_distinct_posts: int = 3,
    min_distinct_affixes: int = 2,
    allow_end_of_batch_paradigm: bool = False,
    fast_track_min_posts: int = 2,
    fast_track_min_occurrences: int = 2,
) -> Tuple[bool, str]:
    """
    Evaluates whether a buffered candidate stem satisfies promotion criteria:
      1. Cross-post paradigm threshold: distinct_posts >= min_distinct_posts and distinct_affixes >= min_distinct_affixes.
      2. Strict voiceless / devoiced loanword coda assimilation: distinct_posts >= fast_track_min_posts,
         occurrences >= fast_track_min_occurrences, stem length >= 4, voiceless coda or devoiced
         loanword stop in DEVOICED_LOAN_CODAS ({'б', 'в', 'г', 'д'}), and at least one suffix
         starting with a voiceless stop onset ('т', 'қ', 'к', 'п') satisfying bilateral assimilation.
      3. End-of-batch multi-post paradigm: distinct_posts >= 2, distinct_affixes >= 2, stem length >= 4,
         and all observed suffixes satisfy coda assimilation.
    """
    posts: Set[str] = set(entry.get("posts", set()))
    affixes: Set[str] = set(entry.get("affixes", set()))
    coda: str = str(entry.get("coda", "voiced"))
    occurrences: int = int(entry.get("count", len(posts)))

    if len(posts) >= min_distinct_posts and len(affixes) >= min_distinct_affixes:
        return True, "cross_post_recurrence"

    has_voiceless_or_devoiced_coda = (
        coda == "voiceless"
        or (bool(stem) and stem[-1].lower() in DEVOICED_LOAN_CODAS)
    )
    if (
        len(posts) >= fast_track_min_posts
        and occurrences >= fast_track_min_occurrences
        and has_voiceless_or_devoiced_coda
        and len(stem) >= 4
        and affixes
        and all(passes_coda_assimilation(stem, sfx) for sfx in affixes)
        and any(
            sfx.lstrip("-")[0].lower() in STRICT_VOICELESS_ASSIMILATION_ONSETS
            for sfx in affixes
            if sfx.lstrip("-")
        )
    ):
        return True, "voiceless_coda_assimilation"

    if (
        allow_end_of_batch_paradigm
        and len(posts) >= 2
        and len(affixes) >= 2
        and len(stem) >= 4
        and all(passes_coda_assimilation(stem, sfx) for sfx in affixes)
    ):
        return True, "multi_post_paradigm"

    return False, ""


@dataclass
class SentinelRunStats:
    """Audit and runtime metrics container for an AutoFSTSentinel run."""
    run_timestamp: str = field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())
    batches_processed: int = 0
    comments_scored: int = 0
    ai_spam_rejected: int = 0
    human_accepted: int = 0
    promoted_stems: List[str] = field(default_factory=list)
    pending_buffer_size: int = 0
    guard_rejections: List[Tuple[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_timestamp": self.run_timestamp,
            "batches_processed": self.batches_processed,
            "comments_scored": self.comments_scored,
            "ai_spam_rejected": self.ai_spam_rejected,
            "human_accepted": self.human_accepted,
            "promoted_stems": self.promoted_stems,
            "pending_buffer_size": self.pending_buffer_size,
            "guard_rejections": self.guard_rejections,
        }


class AutoFSTSentinel:
    """
    Continuous active-learning sentinel:
    1. Filters verified social comments via ONNXDualStreamDetector (rejecting AI spam).
    2. Identifies unknown words and peels legitimate Kazakh suffixes.
    3. Maintains persistent cross-post memory buffer (data/sentinel_buffer.json) for candidate root recurrence.
    4. Validates and promotes candidates to DynamicFSTOverlay with RegressionGuard.
    """

    def __init__(
        self,
        detector: Optional[Any] = None,
        overlay: Optional[DynamicFSTOverlay] = None,
        inducer: Optional[AutoFSTInducer] = None,
        restorer: Optional[MorphophonologicalRestorer] = None,
        guard: Optional[RegressionGuard] = None,
        min_distinct_posts: int = 3,
        min_distinct_affixes: int = 2,
        lexicon_path: str = "data/discovered_lexicon.json",
        audit_path: str = "data/sentinel_audit.json",
        buffer_path: Optional[str] = None,
        enable_morphophonological_promotion: bool = True,
        fast_track_min_posts: int = 2,
        fast_track_min_occurrences: int = 2,
        dry_run: bool = False,
    ) -> None:
        self.min_distinct_posts = int(min_distinct_posts)
        self.min_distinct_affixes = int(min_distinct_affixes)
        self.fast_track_min_posts = int(fast_track_min_posts)
        self.fast_track_min_occurrences = int(fast_track_min_occurrences)
        self.lexicon_path = lexicon_path
        self.audit_path = audit_path
        self.enable_morphophonological_promotion = bool(enable_morphophonological_promotion)
        self.dry_run = bool(dry_run)

        if buffer_path is not None:
            self.buffer_path = buffer_path
        elif lexicon_path == "data/discovered_lexicon.json":
            self.buffer_path = "data/sentinel_buffer.json"
        else:
            self.buffer_path = os.path.join(
                os.path.dirname(os.path.abspath(lexicon_path)),
                "sentinel_buffer.json",
            )

        self.detector = detector or ONNXDualStreamDetector()
        self.overlay = overlay or DynamicFSTOverlay(
            lexicon_path=self.lexicon_path,
            auto_load_discovered=os.path.isfile(self.lexicon_path),
        )
        self.guard = guard or RegressionGuard()
        self.inducer = inducer or AutoFSTInducer(guard=self.guard)
        self.restorer = restorer or MorphophonologicalRestorer()

        # Candidate buffer: Map[canon_stem -> dict]
        self.buffer: Dict[str, Dict[str, Any]] = {}

        # Load existing discovered lexicon if present
        if os.path.isfile(self.lexicon_path):
            try:
                self.overlay.load_from_json(self.lexicon_path)
            except Exception:
                pass

        # Load persistent candidate buffer if present
        self.load_buffer()

    def load_buffer(self, path: Optional[str] = None) -> int:
        """
        Loads persisted candidate buffer from JSON, converting sorted lists back into Python sets.
        Gracefully handles missing, empty, or corrupted JSON files.
        """
        target_path = path or self.buffer_path
        if not target_path or not os.path.isfile(target_path):
            return 0
        try:
            with open(target_path, "r", encoding="utf-8") as f:
                raw_text = f.read().strip()
            if not raw_text:
                self.buffer = {}
                return 0
            payload = json.loads(raw_text)
        except Exception:
            self.buffer = {}
            return 0

        if not isinstance(payload, dict):
            self.buffer = {}
            return 0

        candidates = payload.get("candidates", payload if "candidates" not in payload else {})
        if not isinstance(candidates, dict):
            self.buffer = {}
            return 0

        loaded = 0
        for stem, meta in candidates.items():
            if not isinstance(stem, str) or not isinstance(meta, dict):
                continue
            canon_stem = stem.strip().lower()
            if not canon_stem or canon_stem in self.overlay.custom_lexicon:
                continue

            raw_posts = meta.get("posts", [])
            raw_affixes = meta.get("affixes", [])
            posts_set = {str(p) for p in raw_posts if str(p).strip()} if isinstance(raw_posts, (list, set, tuple)) else set()
            affixes_set = {str(a) for a in raw_affixes if str(a).strip()} if isinstance(raw_affixes, (list, set, tuple)) else set()
            affixes_list = sorted(affixes_set)
            is_native_variant = (
                any(
                    self.guard.is_inflected_native_variant(canon_stem, peeled_suffixes=[sfx])
                    for sfx in affixes_list
                )
                if affixes_list
                else self.guard.is_inflected_native_variant(canon_stem)
            )
            if self.guard.is_reserved_native(canon_stem) or is_native_variant:
                continue

            self.buffer[canon_stem] = {
                "posts": posts_set,
                "affixes": affixes_set,
                "count": int(meta.get("count", max(1, len(posts_set)))),
                "harmony": str(meta.get("harmony", "hard")),
                "coda": str(meta.get("coda", "voiced")),
            }
            loaded += 1

        return loaded

    def save_buffer(self, path: Optional[str] = None) -> None:
        """
        Atomically saves current candidate buffer to JSON, converting sets to sorted lists.
        """
        if self.dry_run:
            return
        target_path = path or self.buffer_path
        target_dir = os.path.dirname(os.path.abspath(target_path))
        os.makedirs(target_dir, exist_ok=True)

        serialized_candidates: Dict[str, Dict[str, Any]] = {}
        for stem in sorted(self.buffer.keys()):
            entry = self.buffer[stem]
            serialized_candidates[stem] = {
                "posts": sorted(list(entry.get("posts", set()))),
                "affixes": sorted(list(entry.get("affixes", set()))),
                "count": int(entry.get("count", 0)),
                "harmony": str(entry.get("harmony", "hard")),
                "coda": str(entry.get("coda", "voiced")),
            }

        payload = {
            "version": "1.0.0",
            "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "pending_count": len(serialized_candidates),
            "candidates": serialized_candidates,
        }

        tmp_fd, tmp_path = tempfile.mkstemp(dir=target_dir, prefix="sentinel_buf_", suffix=".tmp")
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, target_path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def _try_promote_candidate(
        self,
        canon_stem: str,
        entry: Dict[str, Any],
        stats: SentinelRunStats,
        allow_end_of_batch_paradigm: bool = False,
    ) -> bool:
        if self.enable_morphophonological_promotion:
            should_promote, promotion_rule = passes_morphophonological_promotion(
                canon_stem,
                entry,
                min_distinct_posts=self.min_distinct_posts,
                min_distinct_affixes=self.min_distinct_affixes,
                allow_end_of_batch_paradigm=allow_end_of_batch_paradigm,
                fast_track_min_posts=self.fast_track_min_posts,
                fast_track_min_occurrences=self.fast_track_min_occurrences,
            )
        else:
            should_promote = (
                len(entry["posts"]) >= self.min_distinct_posts
                and len(entry["affixes"]) >= self.min_distinct_affixes
            )
            promotion_rule = "cross_post_recurrence" if should_promote else ""

        if not should_promote:
            return False

        affixes_list = sorted(entry.get("affixes", set()))
        if len(affixes_list) <= 1:
            peeled_arg = affixes_list or None
        else:
            matched_sfx = next(
                (
                    sfx
                    for sfx in affixes_list
                    if self.guard.is_inflected_native_variant(canon_stem, peeled_suffixes=[sfx])
                ),
                None,
            )
            peeled_arg = [matched_sfx] if matched_sfx is not None else None

        ok, reason = self.guard.validate_candidate(
            canon_stem,
            peeled_suffixes=peeled_arg,
        )
        if ok:
            metadata = {
                "harmony": entry["harmony"],
                "coda": entry["coda"],
                "origin": "threads_sentinel",
                "promotion_rule": promotion_rule,
                "occurrences": entry["count"],
                "distinct_posts": len(entry["posts"]),
                "suffix_count": len(entry["affixes"]),
                "observed_affixes": sorted(list(entry["affixes"])),
                "induced_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
            self.overlay.register_root(canon_stem, metadata)
            if canon_stem not in stats.promoted_stems:
                stats.promoted_stems.append(canon_stem)
            self.buffer.pop(canon_stem, None)
            return True
        else:
            if (canon_stem, reason) not in stats.guard_rejections:
                stats.guard_rejections.append((canon_stem, reason))
            return False

    def process_batch(self, batch_data: Dict[str, Any]) -> SentinelRunStats:
        """
        Processes a staged Threads batch adhering to the Sentinel specification.
        """
        stats = SentinelRunStats(batches_processed=1)
        items = batch_data.get("items", [])
        accepted_items: List[Tuple[str, List[str]]] = []
        batch_tokens: List[str] = []

        for item in items:
            if not item.get("verified") or item.get("discarded"):
                continue

            stats.comments_scored += 1
            text = str(item.get("text_anonymized") or item.get("text") or "").strip()
            if not text:
                continue

            # 1. AI Contamination Gate
            det_res = self.detector.predict_document(text)
            if hasattr(self.detector, "fallback_detector") and self.detector.fallback_detector is not None:
                heur_prob = float(self.detector.fallback_detector._score_chunk(text)[0])
                is_ai = bool(
                    heur_prob >= 0.50
                    or (det_res.document_ai_probability >= 0.98 and heur_prob >= 0.25)
                )
            else:
                is_ai = bool(
                    det_res.document_ai_probability >= self.detector.calibrated_threshold
                    or det_res.verdict in ("Machine-Generated", "Partially AI / Hybrid")
                )
            if is_ai:
                stats.ai_spam_rejected += 1
                continue

            stats.human_accepted += 1
            post_id = str(item.get("post_id") or item.get("comment_id") or "p_default")
            words = re.findall(r"[а-яёәіңғүұқөһА-ЯЁӘІҢҒҮҰҚӨҺa-zA-Z0-9\-]+", text)
            accepted_items.append((post_id, words))
            for word in words:
                token_clean = word.strip().lower()
                if len(token_clean) >= 3:
                    batch_tokens.append(token_clean)

        batch_consonant_stems = self.inducer.collect_consonant_stems(batch_tokens)
        overlay_roots = getattr(self.overlay, "loanword_roots", self.overlay.custom_lexicon)
        for existing_root in (*self.buffer, *overlay_roots):
            if existing_root.endswith("с"):
                batch_consonant_stems.add(existing_root)

        for post_id, words in accepted_items:
            # 2. Tokenize and inspect candidate words
            for token in words:
                token_clean = token.strip().lower()
                if len(token_clean) < 4:
                    continue

                if token_clean in self.overlay.custom_lexicon:
                    continue
                if hasattr(self.overlay, "loanword_roots") and token_clean in self.overlay.loanword_roots:
                    continue
                if self.guard.is_reserved_native(token_clean):
                    continue

                # 3. Induce stem via affix peeling
                cand = self.inducer.induce_stem(
                    token_clean,
                    batch_consonant_stems=batch_consonant_stems,
                )
                if cand is None or not cand.suffixes:
                    continue

                # 4. Check Coda Assimilation
                first_sfx = cand.suffixes[0]
                if not passes_coda_assimilation(cand.stem, first_sfx):
                    continue

                # 5. Restore Canonical Stem
                known_custom = set(self.overlay.custom_lexicon.keys())
                canon_stem = self.restorer.restore_stem(cand.stem.lower(), first_sfx, known_custom)
                if (
                    len(canon_stem) < 3
                    or self.guard.is_reserved_native(canon_stem)
                    or self.guard.is_inflected_native_variant(canon_stem, peeled_suffixes=cand.suffixes)
                ):
                    continue
                if canon_stem in self.overlay.custom_lexicon:
                    continue

                # 6. Accumulate into Memory Buffer
                entry = self.buffer.setdefault(
                    canon_stem,
                    {
                        "posts": set(),
                        "affixes": set(),
                        "count": 0,
                        "harmony": cand.harmony,
                        "coda": cand.coda,
                    },
                )
                entry["posts"].add(post_id)
                entry["affixes"].add(first_sfx)
                entry["count"] += 1
                entry["harmony"] = cand.harmony
                entry["coda"] = cand.coda

                # 7. Check immediate promotion threshold (Cross-Post >= min_distinct_posts or Strict Voiceless Coda)
                self._try_promote_candidate(
                    canon_stem,
                    entry,
                    stats,
                    allow_end_of_batch_paradigm=False,
                )

        # 8. End-of-batch multi-post paradigm evaluation (for stems recurring across >= 2 posts & >= 2 affixes)
        if self.enable_morphophonological_promotion:
            for canon_stem in list(self.buffer.keys()):
                entry = self.buffer.get(canon_stem)
                if entry is not None:
                    self._try_promote_candidate(
                        canon_stem,
                        entry,
                        stats,
                        allow_end_of_batch_paradigm=True,
                    )

        stats.pending_buffer_size = len(self.buffer)
        self.save_buffer()
        self.save_discovered_lexicon()
        self.save_audit(stats)
        return stats

    def replay_staged_batches(
        self,
        staged_dir: str = "data/threads_staged",
        force_replay: bool = True,
    ) -> SentinelRunStats:
        """
        Replays verified staged batches in staged_dir through the sentinel pipeline,
        persisting the accumulated candidate buffer and promoted lexicon roots.
        """
        aggregate_stats = SentinelRunStats(batches_processed=0)
        if not os.path.isdir(staged_dir):
            aggregate_stats.pending_buffer_size = len(self.buffer)
            return aggregate_stats

        batch_files = sorted(glob.glob(os.path.join(staged_dir, "batch_*.json")))
        for filepath in batch_files:
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    batch_data = json.load(f)
            except Exception:
                continue

            if not batch_data.get("verified", False):
                continue
            if not force_replay and batch_data.get("sentinel_processed", False):
                continue

            st = self.process_batch(batch_data)
            aggregate_stats.batches_processed += st.batches_processed
            aggregate_stats.comments_scored += st.comments_scored
            aggregate_stats.ai_spam_rejected += st.ai_spam_rejected
            aggregate_stats.human_accepted += st.human_accepted
            for stem in st.promoted_stems:
                if stem not in aggregate_stats.promoted_stems:
                    aggregate_stats.promoted_stems.append(stem)
            for rej in st.guard_rejections:
                if rej not in aggregate_stats.guard_rejections:
                    aggregate_stats.guard_rejections.append(rej)

        aggregate_stats.pending_buffer_size = len(self.buffer)
        return aggregate_stats

    def save_discovered_lexicon(self) -> None:
        """Saves current custom roots to discovered lexicon JSON."""
        if self.dry_run:
            return
        self.overlay.save_to_json(self.lexicon_path)

    def save_audit(self, stats: SentinelRunStats) -> None:
        """Atomically saves run statistics to sentinel audit JSON log with historical log."""
        if self.dry_run:
            return
        target_dir = os.path.dirname(os.path.abspath(self.audit_path))
        os.makedirs(target_dir, exist_ok=True)
        history: List[Dict[str, Any]] = []
        if os.path.isfile(self.audit_path):
            try:
                with open(self.audit_path, "r", encoding="utf-8") as f:
                    existing = json.load(f)
                    if isinstance(existing, dict):
                        if "history" in existing and isinstance(existing["history"], list):
                            history = existing["history"]
                        else:
                            clean_copy = {k: v for k, v in existing.items() if k != "history"}
                            history = [clean_copy]
                    elif isinstance(existing, list):
                        history = existing
            except Exception:
                history = []

        current_run = stats.to_dict()
        history.append(current_run)

        audit_payload = dict(current_run)
        audit_payload["history"] = history

        tmp_fd, tmp_path = tempfile.mkstemp(dir=target_dir, prefix="audit_", suffix=".tmp")
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                json.dump(audit_payload, f, indent=2, ensure_ascii=False)
            os.replace(tmp_path, self.audit_path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
