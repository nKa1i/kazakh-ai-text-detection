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
    _collect_snippets_for_stem,
    _load_all_staged_records,
    _preliminary_classification_and_note,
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
            "кафе", "хостес", "админ", "администратор", "менеджер", "бариста", "терминал",
            "барбершоп", "заказ", "пост", "стил",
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
        if not os.path.isdir(os.path.join(PROJECT_ROOT, "data", "threads_staged")):
            self.skipTest("Local-only gitignored data/threads_staged is not present")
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
        if not os.path.isdir(abs_staged):
            self.skipTest("Local-only gitignored data/threads_staged is not present")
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
                        "pending_count": 4,
                        "candidates": {
                            "бариста": {
                                "posts": ["post_unknown"],
                                "affixes": ["лар"],
                                "count": 2,
                                "harmony": "hard",
                                "coda": "voiced",
                            },
                            "енд": {
                                "posts": ["p1", "p2", "p3"],
                                "affixes": ["і"],
                                "count": 5,
                                "harmony": "soft",
                                "coda": "voiced",
                            },
                            "жоғар": {
                                "posts": ["p1", "p2"],
                                "affixes": ["ы"],
                                "count": 4,
                                "harmony": "hard",
                                "coda": "voiced",
                            },
                            "кофе": {
                                "posts": ["post_unknown"],
                                "affixes": ["ні"],
                                "count": 3,
                                "harmony": "soft",
                                "coda": "voiced",
                            },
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
            with open(md_out, "r", encoding="utf-8") as f:
                md_text = f.read()

            self.assertEqual(payload["staged_dir"], "data/social_staged_v2")
            self.assertEqual(payload["confirmed_loanword"], 1)
            self.assertEqual(payload["pending_native_review"], 0)
            self.assertEqual(payload["pending_buffer_candidates_count"], 4)
            self.assertEqual(payload["buffer_native_leak_count"], 2)
            self.assertIn("top_pending_candidates", payload)
            self.assertEqual(payload["top_pending_candidates"][0]["stem"], "енд")
            self.assertTrue(payload["top_pending_candidates"][0]["guard_blocked"])
            self.assertGreaterEqual(len(payload["stems"][0]["context_snippets"]), 1)
            self.assertIn("Buffer metadata", payload["stems"][0]["linguistic_note"])
            self.assertIn("Pending buffer candidates", md_text)
            self.assertIn("Buffer native leak count", md_text)
            self.assertIn("Top Pending Buffer Candidates", md_text)

    def test_social_staged_v2_and_alternate_schemas_never_emit_empty_ids(self):
        v2_records = _load_all_staged_records("data/social_staged_v2")
        self.assertGreaterEqual(len(v2_records), 200)
        for rec in v2_records:
            self.assertTrue(bool(rec["batch_id"]), f"Empty batch_id in {rec}")
            self.assertTrue(bool(rec["comment_id"]), f"Empty comment_id in {rec}")
            self.assertTrue(bool(rec["post_id"]), f"Empty post_id in {rec}")

        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "batch_comments.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "verified": True,
                        "comments": [
                            {
                                "id": "c_alt_1",
                                "root_post_id": "p_root_1",
                                "text": "Лимонад жақсы екен",
                                "verified": True,
                            }
                        ],
                    },
                    f,
                    ensure_ascii=False,
                )
            with open(os.path.join(tmpdir, "batch_posts.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "posts": [
                            {
                                "id": "p_nested_1",
                                "comments": [
                                    {
                                        "id": "c_nested_1",
                                        "text_anonymized": "Адресі дұрыс",
                                        "verified": True,
                                    }
                                ],
                            }
                        ]
                    },
                    f,
                    ensure_ascii=False,
                )
            with open(os.path.join(tmpdir, "batch_sparse.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "verified": True,
                        "items": [
                            {
                                "text_anonymized": "Сервисі керемет",
                                "verified": True,
                            }
                        ],
                    },
                    f,
                    ensure_ascii=False,
                )

            records = _load_all_staged_records(tmpdir)
            self.assertEqual(len(records), 3)
            by_text = {r["text"]: r for r in records}
            self.assertEqual(by_text["Лимонад жақсы екен"]["batch_id"], "batch_comments")
            self.assertEqual(by_text["Лимонад жақсы екен"]["comment_id"], "c_alt_1")
            self.assertEqual(by_text["Лимонад жақсы екен"]["post_id"], "p_root_1")
            self.assertEqual(by_text["Адресі дұрыс"]["batch_id"], "batch_posts")
            self.assertEqual(by_text["Адресі дұрыс"]["comment_id"], "c_nested_1")
            self.assertEqual(by_text["Адресі дұрыс"]["post_id"], "p_nested_1")
            self.assertEqual(by_text["Сервисі керемет"]["batch_id"], "batch_sparse")
            self.assertTrue(bool(by_text["Сервисі керемет"]["comment_id"]))
            self.assertTrue(bool(by_text["Сервисі керемет"]["post_id"]))

    def test_preliminary_classification_aligned_with_confirmed_loanwords(self):
        for stem in ("адрес", "лимонад"):
            cls_name, note = _preliminary_classification_and_note(stem, in_guard=False)
            self.assertEqual(cls_name, "genuine_loanword")
            self.assertNotIn("requires native", note.lower())
            self.assertNotIn("unclassified", note.lower())

        unseen_cls, unseen_note = _preliminary_classification_and_note("неологизмтест", in_guard=False)
        self.assertEqual(unseen_cls, "unclassified_candidate")
        self.assertIn("requires native", unseen_note.lower())

        with tempfile.TemporaryDirectory() as tmpdir:
            lex_path = os.path.join(tmpdir, "lex_rescued.json")
            with open(lex_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": "1.0.0",
                        "roots": {
                            "адрес": {
                                "harmony": "soft",
                                "coda": "voiceless",
                                "promotion_rule": "voiceless_coda_assimilation",
                                "occurrences": 2,
                                "distinct_posts": 2,
                                "observed_affixes": ["ті", "ке"],
                            },
                            "лимонад": {
                                "harmony": "hard",
                                "coda": "voiced",
                                "promotion_rule": "voiceless_coda_assimilation",
                                "occurrences": 2,
                                "distinct_posts": 2,
                                "observed_affixes": ["тан", "ты"],
                            },
                        },
                    },
                    f,
                    ensure_ascii=False,
                )
            payload = export_stem_audit(
                lexicon_path=lex_path,
                staged_dir="data/social_staged_v2",
                json_out_path=os.path.join(tmpdir, "audit.json"),
                md_out_path=os.path.join(tmpdir, "audit.md"),
            )
            self.assertEqual(payload["genuine_loanword_count"], 2)
            self.assertEqual(payload["confirmed_loanword"], 2)
            self.assertEqual(payload["pending_native_review"], 0)
            for item in payload["stems"]:
                self.assertEqual(item["preliminary_classification"], "genuine_loanword")
                self.assertNotIn("requires native", item["linguistic_note"].lower())

    def test_collect_snippets_prioritizes_preferred_posts_without_unrelated_fallback(self):
        comments = [
            {
                "batch_id": "b1",
                "comment_id": "c_other_match",
                "post_id": "post_other",
                "text": "Баристалар таңертең келді",
                "tokens": ["баристалар", "таңертең", "келді"],
            },
            {
                "batch_id": "b1",
                "comment_id": "c_pref_unrelated",
                "post_id": "post_pref",
                "text": "Бүгін ауа райы тамаша",
                "tokens": ["бүгін", "ауа", "райы", "тамаша"],
            },
            {
                "batch_id": "b1",
                "comment_id": "c_pref_match",
                "post_id": "post_pref",
                "text": "Жаңа бариста өте жақсы кофе дайындайды",
                "tokens": ["жаңа", "бариста", "өте", "жақсы", "кофе", "дайындайды"],
            },
        ]

        snippets = _collect_snippets_for_stem(
            "бариста",
            comments,
            limit=2,
            preferred_post_ids={"post_pref"},
        )
        self.assertEqual([s["comment_id"] for s in snippets], ["c_pref_match", "c_other_match"])

        # When preferred post has ONLY an unrelated comment, never return it as a blind fallback
        no_match_snippets = _collect_snippets_for_stem(
            "терминал",
            comments,
            limit=2,
            preferred_post_ids={"post_pref"},
        )
        self.assertEqual(no_match_snippets, [])

        # End-to-end check with buffer_path + staged dir verifying prioritization, no blind fallback,
        # and merging of missing buffer affixes into observed_affixes
        with tempfile.TemporaryDirectory() as tmpdir:
            staged_dir = os.path.join(tmpdir, "staged")
            os.makedirs(staged_dir, exist_ok=True)
            with open(os.path.join(staged_dir, "batch_001.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "batch_id": "batch_001",
                        "verified": True,
                        "items": [
                            {
                                "comment_id": "c_other",
                                "post_id": "post_other",
                                "text_anonymized": "Баристалар таңертең келді",
                                "verified": True,
                                "discarded": False,
                            },
                            {
                                "comment_id": "c_pref_unrel",
                                "post_id": "post_pref",
                                "text_anonymized": "Бүгін ауа райы тамаша",
                                "verified": True,
                                "discarded": False,
                            },
                            {
                                "comment_id": "c_pref_hit",
                                "post_id": "post_pref",
                                "text_anonymized": "Жаңа бариста өте жақсы кофе дайындайды",
                                "verified": True,
                                "discarded": False,
                            },
                        ],
                    },
                    f,
                    ensure_ascii=False,
                )
            lex_path = os.path.join(tmpdir, "lex.json")
            buf_path = os.path.join(tmpdir, "buf.json")
            with open(lex_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": "1.0.0",
                        "roots": {
                            "бариста": {
                                "harmony": "hard",
                                "coda": "voiced",
                                "promotion_rule": "cross_post_recurrence",
                                "occurrences": 2,
                                "distinct_posts": 2,
                                "observed_affixes": ["лар"],
                            },
                            "терминал": {
                                "harmony": "hard",
                                "coda": "voiced",
                                "promotion_rule": "cross_post_recurrence",
                                "occurrences": 2,
                                "distinct_posts": 2,
                                "observed_affixes": ["да"],
                            },
                        },
                    },
                    f,
                    ensure_ascii=False,
                )
            with open(buf_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": "1.0.0",
                        "candidates": {
                            "бариста": {
                                "posts": ["post_pref"],
                                "affixes": ["лар", "мен"],
                                "count": 2,
                                "harmony": "hard",
                                "coda": "voiced",
                            },
                            "терминал": {
                                "posts": ["post_pref"],
                                "affixes": ["да"],
                                "count": 1,
                                "harmony": "hard",
                                "coda": "voiced",
                            },
                        },
                    },
                    f,
                    ensure_ascii=False,
                )

            payload = export_stem_audit(
                lexicon_path=lex_path,
                staged_dir=staged_dir,
                buffer_path=buf_path,
                json_out_path=os.path.join(tmpdir, "audit.json"),
                md_out_path=os.path.join(tmpdir, "audit.md"),
            )
            by_stem = {e["stem"]: e for e in payload["stems"]}
            self.assertEqual(
                [s["comment_id"] for s in by_stem["бариста"]["context_snippets"]],
                ["c_pref_hit", "c_other"],
            )
            self.assertEqual(by_stem["бариста"]["observed_affixes"], ["лар", "мен"])
            self.assertEqual(by_stem["терминал"]["context_snippets"], [])

    def test_collect_snippets_matches_voiced_stem_alternations(self):
        comments = [
            {
                "batch_id": "b1",
                "comment_id": "c_sheber",
                "post_id": "p1",
                "text": "Олардың шеберлігі өте жоғары деңгейде",
                "tokens": ["олардың", "шеберлігі", "өте", "жоғары", "деңгейде"],
            },
            {
                "batch_id": "b1",
                "comment_id": "c_urpaq",
                "post_id": "p2",
                "text": "Жас ұрпағымызды қолдауымыз керек",
                "tokens": ["жас", "ұрпағымызды", "қолдауымыз", "керек"],
            },
            {
                "batch_id": "b1",
                "comment_id": "c_kitap",
                "post_id": "p3",
                "text": "Бұл кітабы өте қызықты екен",
                "tokens": ["бұл", "кітабы", "өте", "қызықты", "екен"],
            },
        ]

        sheber_snips = _collect_snippets_for_stem("шеберлік", comments, limit=2)
        self.assertEqual([s["comment_id"] for s in sheber_snips], ["c_sheber"])

        urpaq_snips = _collect_snippets_for_stem("ұрпақ", comments, limit=2)
        self.assertEqual([s["comment_id"] for s in urpaq_snips], ["c_urpaq"])

        kitap_snips = _collect_snippets_for_stem("кітап", comments, limit=2)
        self.assertEqual([s["comment_id"] for s in kitap_snips], ["c_kitap"])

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

    def test_v2_export_has_zero_pending_and_zero_native_false_positives(self):
        lex_v2 = os.path.join(PROJECT_ROOT, "data", "discovered_lexicon_v2.json")
        buf_v2 = os.path.join(PROJECT_ROOT, "data", "sentinel_buffer_v2.json")
        if not os.path.isfile(lex_v2):
            self.skipTest("v2 discovered_lexicon_v2.json not present")
        with tempfile.TemporaryDirectory() as tmpdir:
            json_out = os.path.join(tmpdir, "v2_audit.json")
            md_out = os.path.join(tmpdir, "v2_audit.md")
            payload = export_stem_audit(
                lexicon_path=lex_v2,
                staged_dir=os.path.join(PROJECT_ROOT, "data", "social_staged_v2"),
                buffer_path=buf_v2 if os.path.isfile(buf_v2) else None,
                json_out_path=json_out,
                md_out_path=md_out,
            )
            self.assertEqual(payload["total_stems"], 12)
            self.assertEqual(payload["confirmed_loanword"], 12)
            self.assertEqual(payload["confirmed_native_false_positive"], 0)
            self.assertEqual(payload["pending_native_review"], 0)
            self.assertEqual(payload.get("buffer_native_leak_count", 0), 0)
            for item in payload["stems"]:
                self.assertEqual(item["reviewer_verdict"], "CONFIRMED_LOANWORD")
                self.assertFalse(item["in_hardened_reserved_guard"])
                self.assertGreaterEqual(len(item["context_snippets"]), 1)
            with open(md_out, "r", encoding="utf-8") as f:
                self.assertIsNone(EMOJI_RE.search(f.read()))


if __name__ == "__main__":
    unittest.main()
