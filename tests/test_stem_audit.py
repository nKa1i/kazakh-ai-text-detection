# -*- coding: utf-8 -*-
"""
tests/test_stem_audit.py: Verifies human-confirmed native-speaker verdicts,
worktree-safe snippet resolution, repo-relative path serialization, and
CLI/API compatibility in src/auto_fst/stem_audit.py.
"""

import json
import os
import re
import sys
import tempfile
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.auto_fst.stem_audit import (
    CONFIRMED_NATIVE_SPEAKER_VERDICTS,
    build_native_speaker_stem_audit,
    export_stem_audit,
    main as stem_audit_main,
)

EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u26ff\u2700-\u27bf\ufe0f]")


class TestStemAuditVerdicts(unittest.TestCase):
    def test_all_v1_v2_and_rescued_stems_have_confirmed_verdicts(self):
        v1_loanwords = {"билет", "официант"}
        v1_native = {
            "қайнат", "жиіркеніш", "мазақ", "қонақ",
            "ниет", "сөйлеу", "сөйле", "қалдыр",
        }
        v2_pre_hardening_loanwords = {
            "кассир", "клиент", "клиенттер", "лаваш",
            "мастер", "ресторан", "салат", "салон",
        }
        v2_pre_hardening_native = {
            "ала", "алма", "алған", "апат", "атақ", "болғ", "біреу", "дәм",
            "дәрігер", "есім", "жасау", "жолдар", "жыл", "жібер", "жүр", "күту",
            "күш", "лайық", "маңыз", "орналас", "орын", "сияқ", "тамақ",
            "тапсырыс", "таң", "түр", "шаш", "шашым", "шеберлік", "істе",
            "қажет", "қорқыныш", "қыздар", "қыс", "үйрену", "ұйық", "ұқып",
        }
        rescued_loanwords = {
            "адрес", "лимонад", "курьер", "сервис", "касса", "бонус", "донер",
            "пицца", "кофе", "суши", "такси", "чек", "пакет", "меню", "шеф",
            "кафе", "хостес", "администратор", "менеджер", "бариста", "терминал",
        }

        for stem in v1_loanwords | v2_pre_hardening_loanwords | rescued_loanwords:
            self.assertIn(stem, CONFIRMED_NATIVE_SPEAKER_VERDICTS)
            verdict, note = CONFIRMED_NATIVE_SPEAKER_VERDICTS[stem]
            self.assertEqual(verdict, "CONFIRMED_LOANWORD", f"Expected CONFIRMED_LOANWORD for '{stem}'")
            self.assertTrue(bool(note.strip()), f"Expected non-empty note for '{stem}'")
            self.assertIsNone(EMOJI_RE.search(note))

        for stem in v1_native | v2_pre_hardening_native:
            self.assertIn(stem, CONFIRMED_NATIVE_SPEAKER_VERDICTS)
            verdict, note = CONFIRMED_NATIVE_SPEAKER_VERDICTS[stem]
            self.assertEqual(verdict, "CONFIRMED_NATIVE", f"Expected CONFIRMED_NATIVE for '{stem}'")
            self.assertTrue(bool(note.strip()), f"Expected non-empty note for '{stem}'")
            self.assertIsNone(EMOJI_RE.search(note))

    def test_v1_export_has_zero_pending_exact_counts_snippets_and_relative_paths(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            json_out = os.path.join(tmpdir, "audit.json")
            md_out = os.path.join(tmpdir, "audit.md")
            payload = export_stem_audit(
                lexicon_path="data/discovered_lexicon.json",
                staged_dir="data/threads_staged",
                json_out_path=json_out,
                md_out_path=md_out,
            )

            required_top_keys = {
                "version",
                "generated_at",
                "lexicon_path",
                "staged_dir",
                "total_stems",
                "single_post_fast_track_count",
                "multi_post_paradigm_count",
                "native_or_inflected_count",
                "genuine_loanword_count",
                "confirmed_loanword",
                "confirmed_native_false_positive",
                "pending_native_review",
                "stems",
            }
            self.assertTrue(required_top_keys.issubset(payload.keys()))

            self.assertEqual(payload["lexicon_path"], "data/discovered_lexicon.json")
            self.assertEqual(payload["staged_dir"], "data/threads_staged")
            self.assertEqual(payload["total_stems"], 10)
            self.assertEqual(payload["pending_native_review"], 0)
            self.assertEqual(payload["confirmed_loanword"], 2)
            self.assertEqual(payload["confirmed_native_false_positive"], 8)

            confirmed_loans = {
                item["stem"]
                for item in payload["stems"]
                if item["reviewer_verdict"] == "CONFIRMED_LOANWORD"
            }
            self.assertEqual(confirmed_loans, {"билет", "официант"})

            for item in payload["stems"]:
                self.assertIn(item["reviewer_verdict"], {"CONFIRMED_LOANWORD", "CONFIRMED_NATIVE"})
                self.assertTrue(bool(item["reviewer_notes"].strip()))
                self.assertGreaterEqual(
                    len(item["context_snippets"]),
                    1,
                    f"Expected preserved context_snippets for v1 stem '{item['stem']}'",
                )

            with open(json_out, "r", encoding="utf-8") as f:
                json_text = f.read()
            with open(md_out, "r", encoding="utf-8") as f:
                md_text = f.read()

            self.assertIsNone(EMOJI_RE.search(json_text))
            self.assertIsNone(EMOJI_RE.search(md_text))
            self.assertNotIn("C:\\", json_text)
            self.assertNotIn("C:\\", md_text)
            self.assertNotIn("c:\\", json_text.lower())
            self.assertNotIn("c:\\", md_text.lower())
            self.assertIn("Confirmed Loanwords", md_text)
            self.assertIn("Confirmed Native False Positives", md_text)
            self.assertIn("Pending Native Review", md_text)
            self.assertIn("CONFIRMED_LOANWORD", md_text)
            self.assertIn("CONFIRMED_NATIVE", md_text)
            self.assertIn("Reviewer notes:", md_text)

    def test_absolute_repo_paths_serialize_as_repo_relative(self):
        abs_lex = os.path.join(PROJECT_ROOT, "data", "discovered_lexicon.json")
        abs_staged = os.path.join(PROJECT_ROOT, "data", "threads_staged")
        with tempfile.TemporaryDirectory() as tmpdir:
            payload = export_stem_audit(
                lexicon_path=abs_lex,
                staged_dir=abs_staged,
                json_out_path=os.path.join(tmpdir, "audit.json"),
                md_out_path=os.path.join(tmpdir, "audit.md"),
            )
            self.assertEqual(payload["lexicon_path"], "data/discovered_lexicon.json")
            self.assertEqual(payload["staged_dir"], "data/threads_staged")
            for item in payload["stems"]:
                self.assertGreaterEqual(len(item["context_snippets"]), 1)

    def test_unseen_stem_defaults_to_pending_native_review(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            lex_path = os.path.join(tmpdir, "lexicon.json")
            with open(lex_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": "1.0.0",
                        "roots": {
                            "билет": {
                                "harmony": "soft",
                                "coda": "voiceless",
                                "promotion_rule": "voiceless_coda_assimilation",
                                "occurrences": 2,
                                "distinct_posts": 2,
                                "observed_affixes": ["тер"],
                            },
                            "қонақ": {
                                "harmony": "hard",
                                "coda": "voiceless",
                                "promotion_rule": "voiceless_coda_assimilation",
                                "occurrences": 2,
                                "distinct_posts": 2,
                                "observed_affixes": ["қа"],
                            },
                            "бұрынсоңдыемеснеологизм": {
                                "harmony": "soft",
                                "coda": "voiced",
                                "promotion_rule": "cross_post_recurrence",
                                "occurrences": 3,
                                "distinct_posts": 3,
                                "observed_affixes": ["дер", "ді"],
                            },
                        },
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )

            payload = export_stem_audit(
                lexicon_path=lex_path,
                staged_dir="data/threads_staged",
                json_out_path=os.path.join(tmpdir, "audit.json"),
                md_out_path=os.path.join(tmpdir, "audit.md"),
            )
            self.assertEqual(payload["total_stems"], 3)
            self.assertEqual(payload["confirmed_loanword"], 1)
            self.assertEqual(payload["confirmed_native_false_positive"], 1)
            self.assertEqual(payload["pending_native_review"], 1)
            unseen = next(
                e for e in payload["stems"] if e["stem"] == "бұрынсоңдыемеснеологизм"
            )
            self.assertEqual(unseen["reviewer_verdict"], "PENDING_NATIVE_REVIEW")
            self.assertEqual(unseen["reviewer_notes"], "")

    def test_buffer_path_and_cli_flags_supported(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            lex_path = os.path.join(tmpdir, "lex_v2.json")
            buf_path = os.path.join(tmpdir, "buf_v2.json")
            json_out = os.path.join(tmpdir, "v2_audit.json")
            md_out = os.path.join(tmpdir, "v2_audit.md")

            with open(lex_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": "1.0.0",
                        "roots": {
                            "бариста": {
                                "harmony": "hard",
                                "coda": "voiced",
                                "promotion_rule": "cross_post_recurrence",
                                "occurrences": 3,
                                "distinct_posts": 3,
                                "observed_affixes": ["лар", "ға"],
                            }
                        },
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
            with open(buf_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": "1.0.0",
                        "pending_count": 1,
                        "candidates": {
                            "кофе": {
                                "posts": ["post_unknown"],
                                "affixes": ["ні"],
                                "count": 1,
                                "harmony": "soft",
                                "coda": "voiced",
                            }
                        },
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )

            exit_code = stem_audit_main(
                [
                    "--lexicon",
                    lex_path,
                    "--staged-dir",
                    "data/social_staged_v2",
                    "--buffer",
                    buf_path,
                    "--json-out",
                    json_out,
                    "--md-out",
                    md_out,
                ]
            )
            self.assertEqual(exit_code, 0)
            with open(json_out, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self.assertEqual(payload["staged_dir"], "data/social_staged_v2")
            self.assertEqual(payload["confirmed_loanword"], 1)
            self.assertEqual(payload["pending_native_review"], 0)
            self.assertGreaterEqual(len(payload["stems"][0]["context_snippets"]), 1)

    def test_build_native_speaker_stem_audit_preserves_legacy_pending_default(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            payload = build_native_speaker_stem_audit(
                lexicon_path="data/discovered_lexicon.json",
                staged_dir="data/threads_staged",
                output_json_path=os.path.join(tmpdir, "legacy.json"),
                output_md_path=os.path.join(tmpdir, "legacy.md"),
            )
            self.assertEqual(payload["total_stems"], 10)
            self.assertEqual(payload["pending_native_review"], 10)
            for item in payload["stems"]:
                self.assertEqual(item["reviewer_verdict"], "PENDING_NATIVE_REVIEW")


if __name__ == "__main__":
    unittest.main()
