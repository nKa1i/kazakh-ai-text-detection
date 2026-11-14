# -*- coding: utf-8 -*-
"""
tests/test_fst_sentinel.py: Unit tests for AutoFSTSentinel and continuous lexicon induction.
"""

import json
import os
import tempfile
import unittest

from models.fst_sentinel import (
    AutoFSTSentinel,
    SentinelRunStats,
    passes_coda_assimilation,
    passes_morphophonological_promotion,
)


class TestAutoFSTSentinel(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.lexicon_path = os.path.join(self.tmpdir.name, "discovered_lexicon.json")
        self.audit_path = os.path.join(self.tmpdir.name, "sentinel_audit.json")

        self.sentinel = AutoFSTSentinel(
            lexicon_path=self.lexicon_path,
            audit_path=self.audit_path,
            min_distinct_posts=3,
            min_distinct_affixes=2,
        )

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_coda_assimilation_rules(self):
        # Voiceless coda + voiceless onset -> valid
        self.assertTrue(passes_coda_assimilation("тапсырыс", "-тан"))
        self.assertTrue(passes_coda_assimilation("скрин", "-деу"))

        # Voiceless coda + voiced onset -> invalid
        self.assertFalse(passes_coda_assimilation("кітап", "-дан"))
        self.assertFalse(passes_coda_assimilation("тапсырыс", "-ден"))

    def test_ai_spam_rejection_at_gate(self):
        batch = {
            "schema_version": "1.0",
            "batch_id": "batch_ai_spam_01",
            "verified": True,
            "items": [
                {
                    "comment_id": "c_ai_1",
                    "post_id": "p_ai_1",
                    "text_anonymized": (
                        "Қорытындылай келе, цифрлық трансформация барлық мемлекеттік "
                        "жүйелер үшін маңызды рөл атқарады және айтарлықтай табыс әкеледі."
                    ),
                    "verified": True,
                    "discarded": False,
                }
            ],
        }
        stats = self.sentinel.process_batch(batch)
        self.assertEqual(stats.ai_spam_rejected, 1)
        self.assertEqual(stats.human_accepted, 0)
        self.assertEqual(len(stats.promoted_stems), 0)

    def test_unverified_or_discarded_items_ignored(self):
        batch = {
            "schema_version": "1.0",
            "batch_id": "batch_unverified",
            "verified": False,
            "items": [
                {
                    "comment_id": "c_unv_1",
                    "post_id": "p_unv_1",
                    "text_anonymized": "Каспиден тауар алдым",
                    "verified": False,
                    "discarded": False,
                },
                {
                    "comment_id": "c_disc_1",
                    "post_id": "p_disc_1",
                    "text_anonymized": "Каспиге ақша салдым",
                    "verified": True,
                    "discarded": True,
                },
            ],
        }
        stats = self.sentinel.process_batch(batch)
        self.assertEqual(stats.comments_scored, 0)
        self.assertEqual(len(self.sentinel.buffer), 0)

    def test_novel_stem_buffer_accumulation_and_promotion(self):
        # 3 distinct human comments across 3 distinct posts introducing "каспи" with diverse affixes
        batch = {
            "schema_version": "1.0",
            "batch_id": "batch_human_kaspi",
            "verified": True,
            "items": [
                {
                    "comment_id": "c_h1",
                    "post_id": "p_h1",
                    "text_anonymized": "Кеше каспиден жаңа тапсырыс бердім, өте жылдам келді.",
                    "verified": True,
                    "discarded": False,
                },
                {
                    "comment_id": "c_h2",
                    "post_id": "p_h2",
                    "text_anonymized": "Бүгін каспиге ақша аудардым, рахмет сізге.",
                    "verified": True,
                    "discarded": False,
                },
                {
                    "comment_id": "c_h3",
                    "post_id": "p_h3",
                    "text_anonymized": "Осы каспидің қосымшасы өте ыңғайлы екен.",
                    "verified": True,
                    "discarded": False,
                },
            ],
        }
        stats = self.sentinel.process_batch(batch)
        self.assertEqual(stats.human_accepted, 3)
        self.assertIn("каспи", stats.promoted_stems)

        # Verify stem is registered in overlay
        self.assertIn("каспи", self.sentinel.overlay.custom_lexicon)

        # Verify persisted JSON artifacts
        self.assertTrue(os.path.isfile(self.lexicon_path))
        with open(self.lexicon_path, "r", encoding="utf-8") as f:
            lex_data = json.load(f)
        self.assertIn("каспи", lex_data["roots"])
        entry = lex_data["roots"]["каспи"]
        self.assertEqual(entry["distinct_posts"], 3)
        self.assertGreaterEqual(entry["suffix_count"], 2)

        self.assertTrue(os.path.isfile(self.audit_path))
        with open(self.audit_path, "r", encoding="utf-8") as f:
            audit_data = json.load(f)
        self.assertIn("promoted_stems", audit_data)
        self.assertIn("каспи", audit_data["promoted_stems"])

    def test_devoiced_loan_coda_limonad_qualifies_for_promotion(self):
        single_post_entry = {
            "posts": {"p1"},
            "affixes": {"тан", "қа", "ты"},
            "count": 2,
            "harmony": "hard",
            "coda": "voiced",
        }
        ok_single_fast, rule_single_fast = passes_morphophonological_promotion(
            "лимонад",
            single_post_entry,
            fast_track_min_posts=1,
        )
        self.assertTrue(ok_single_fast, "Devoiced loanword coda 'д' with voiceless assimilation must qualify")
        self.assertEqual(rule_single_fast, "voiceless_coda_assimilation")

        two_post_entry = {
            "posts": {"p1", "p2"},
            "affixes": {"тан", "қа", "ты"},
            "count": 2,
            "harmony": "hard",
            "coda": "voiced",
        }
        ok_two, rule_two = passes_morphophonological_promotion("лимонад", two_post_entry)
        self.assertTrue(ok_two, "Devoiced loanword coda 'д' across 2 posts must qualify under default threshold")
        self.assertEqual(rule_two, "voiceless_coda_assimilation")

        invalid_voiced_onset_entry = {
            "posts": {"p1", "p2"},
            "affixes": {"дан"},
            "count": 2,
            "harmony": "hard",
            "coda": "voiced",
        }
        ok_bad, _ = passes_morphophonological_promotion("лимонад", invalid_voiced_onset_entry)
        self.assertFalse(ok_bad, "Devoiced loanword coda 'д' must reject voiced onset '-дан'")

    def test_clipped_native_stem_blocked_and_loanwords_clean_during_sentinel_ingestion(self):
        batch = {
            "schema_version": "1.0",
            "batch_id": "batch_clipped_and_loans",
            "verified": True,
            "items": [
                {
                    "comment_id": "c_1",
                    "post_id": "p_1",
                    "text_anonymized": (
                        "Бұл өте әдемі сияқты көрінді, біреу болған жолдар қалды. "
                        "Адресі дұрыс екен, лимонадтан дәм таттық."
                    ),
                    "verified": True,
                    "discarded": False,
                },
                {
                    "comment_id": "c_2",
                    "post_id": "p_2",
                    "text_anonymized": (
                        "Жолдар жабық, біреудің пікірі болғысы келді, "
                        "әдемі жердегі адресімен лимонадтары өте жақсы екен."
                    ),
                    "verified": True,
                    "discarded": False,
                },
                {
                    "comment_id": "c_3",
                    "post_id": "p_3",
                    "text_anonymized": (
                        "Кеше жаңа адресімді айтып жібердім, лимонадты өте тез әкеп берді, "
                        "көп рахмет сізге."
                    ),
                    "verified": True,
                    "discarded": False,
                },
            ],
        }
        stats = self.sentinel.process_batch(batch)
        for blocked in ("сияқ", "әдем", "біреу", "болғ", "жолдар", "адре", "адресі", "адресім"):
            self.assertNotIn(blocked, self.sentinel.buffer, f"Blocked/sliced stem '{blocked}' leaked into sentinel buffer")
            self.assertNotIn(blocked, self.sentinel.overlay.custom_lexicon)

        self.assertIn("лимонад", stats.promoted_stems)
        self.assertIn("лимонад", self.sentinel.overlay.custom_lexicon)
        self.assertIn("адрес", stats.promoted_stems)
        self.assertIn("адрес", self.sentinel.overlay.custom_lexicon)

    def test_reviewer_edge_cases_and_guard_rejection_tracking_in_sentinel(self):
        batch = {
            "schema_version": "1.0",
            "batch_id": "batch_reviewer_edge_cases",
            "verified": True,
            "items": [
                {
                    "comment_id": "c_e1",
                    "post_id": "p_e1",
                    "text_anonymized": (
                        "Ертең бариста берген лимонады өте дәмді екені көрінді, "
                        "адресің де бонусын да тауып, вместе барамын дедім."
                    ),
                    "verified": True,
                    "discarded": False,
                },
                {
                    "comment_id": "c_e2",
                    "post_id": "p_e2",
                    "text_anonymized": (
                        "Бүгін лимонадын ішіп, сервисің мен вопросы туралы клиенттерімізбен "
                        "сөйлесіп, адрестердегі кафелердегі фотосы үшін беремін."
                    ),
                    "verified": True,
                    "discarded": False,
                },
                {
                    "comment_id": "c_e3",
                    "post_id": "p_e3",
                    "text_anonymized": (
                        "Кеше кешке клиентімін деп кірдім, клиенттерінің, клиенттеріңізбен бірге "
                        "жүрмін, өтінемін лимонадты тез алайықшы."
                    ),
                    "verified": True,
                    "discarded": False,
                },
            ],
        }
        stats = self.sentinel.process_batch(batch)
        for forbidden in (
            "барам", "берем", "жүрм", "өтінем", "вмес", "еке", "екен",
            "бар", "бер", "жүр", "барис", "вопро", "бону", "адре",
            "серви", "лимон", "лимона", "клиентім", "клиенттер",
            "клиенттеріміз", "клиенттеріңіз", "адрестер", "кафелер",
        ):
            self.assertNotIn(forbidden, self.sentinel.buffer, f"Forbidden stem '{forbidden}' leaked into sentinel buffer")
            self.assertNotIn(forbidden, self.sentinel.overlay.custom_lexicon)

        # Clean loanwords from those posts must resolve to their true roots
        promoted_or_buffered = set(self.sentinel.buffer.keys()) | set(self.sentinel.overlay.custom_lexicon.keys())
        self.assertIn("лимонад", stats.promoted_stems)
        self.assertIn("клиент", promoted_or_buffered)
        self.assertIn("адрес", promoted_or_buffered)

        # _try_promote_candidate must record guard rejections rather than returning silently
        rej_stats = SentinelRunStats(batches_processed=1)
        ok = self.sentinel._try_promote_candidate(
            "сияқ",
            {
                "posts": {"p_r1", "p_r2", "p_r3"},
                "affixes": {"-ты", "-тан"},
                "count": 3,
                "harmony": "hard",
                "coda": "voiceless",
            },
            rej_stats,
        )
        self.assertFalse(ok)
        self.assertTrue(
            any(stem == "сияқ" for stem, _reason in rej_stats.guard_rejections),
            f"Expected guard_rejections to record 'сияқ', got {rej_stats.guard_rejections}",
        )


if __name__ == "__main__":
    unittest.main()
