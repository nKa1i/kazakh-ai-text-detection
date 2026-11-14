"""Unit tests for RegressionGuard sandbox verification."""

import os
import sys
import tempfile
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.auto_fst.guard import RegressionGuard


class TestRegressionGuard(unittest.TestCase):
    def setUp(self):
        self.guard = RegressionGuard()

    def test_valid_candidate_passes(self):
        passed, reason = self.guard.validate_candidate("вайб")
        self.assertTrue(passed)
        self.assertEqual(reason, "Validation passed: 100% agreement on golden baseline.")

    def test_harmful_prefix_candidate_rejected(self):
        # A candidate that matches a common native stem or function word must be rejected
        passed, reason = self.guard.validate_candidate("бол")
        self.assertFalse(passed)
        self.assertIn("Reserved native root", reason)

    def test_extended_native_stems_rejected(self):
        # Extended native stems must also be protected from slang collision
        for stem in ["ғалым", "мемлекет", "білім", "тарих", "қоғам"]:
            passed, reason = self.guard.validate_candidate(stem)
            self.assertFalse(passed, f"Stem '{stem}' should be reserved")
            self.assertIn("Reserved native root", reason)

    def test_short_length_candidate_rejected(self):
        passed, reason = self.guard.validate_candidate("а")
        self.assertFalse(passed)
        self.assertIn("minimum length", reason.lower())

    def test_golden_sentences_coverage(self):
        self.assertGreaterEqual(len(self.guard.golden_parses), 5)

    def test_confirmed_v1_and_v2_native_and_clipped_stems_are_blocked(self):
        guard = RegressionGuard()

        v1_confirmed_native = [
            "қайнат", "жиіркеніш", "мазақ", "қонақ",
            "ниет", "сөйлеу", "сөйле", "қалдыр",
        ]
        v2_leaked_native_and_clipped = [
            "ала", "алма", "алған", "апат", "атақ", "болғ", "біреу",
            "дәм", "дәрігер", "есім", "жасау", "жолдар", "жыл", "жібер",
            "жүр", "күту", "күш", "лайық", "маңыз", "орналас", "орын",
            "сияқ", "тамақ", "тапсырыс", "таң", "түр", "шаш", "шашым",
            "шеберлік", "істе", "қажет", "қорқыныш", "қыздар", "қыс",
            "үйрену", "ұйық", "ұқып",
        ]
        extra_clipped_stems = [
            "әдем", "екінш", "бірінш", "жоғар", "енд", "бәр",
            "алғашқ", "дөрек", "сыпай",
        ]

        for stem in v1_confirmed_native + v2_leaked_native_and_clipped + extra_clipped_stems:
            blocked = guard.is_reserved_native(stem) or guard.is_inflected_native_variant(stem)
            self.assertTrue(blocked, f"Expected native/clipped stem '{stem}' to be blocked by RegressionGuard")
            ok, _ = guard.validate_candidate(stem)
            self.assertFalse(ok, f"Expected validate_candidate('{stem}') to reject native/clipped stem")

    def test_clipped_stem_recomposition_with_peeled_suffixes(self):
        guard = RegressionGuard()
        cases = [
            ("сияқ", ["-ты"]),
            ("ұйық", ["-та"]),
            ("әдем", ["-і"]),
            ("екінш", ["-і"]),
            ("бірінш", ["-і"]),
            ("болғ", ["-ан"]),
            ("берд", ["-ім"]),
            ("бермед", ["-ім"]),
            ("болш", ["-ы"]),
            ("сыртқ", ["-ы"]),
            ("берс", ["-і", "-н"]),
            ("тег", ["-і", "-н"]),
            ("жоқп", ["-ы", "-н"]),
            ("таңғ", ["-ы"]),
            ("ертеңг", ["-і"]),
            ("келг", ["-ім"]),
        ]
        for stem, peeled in cases:
            self.assertTrue(
                guard.is_inflected_native_variant(stem, peeled_suffixes=peeled),
                f"Expected clipped stem '{stem}' + {peeled} to recompose to a native word",
            )

        # True loanword inflections of 'тег' remain unblocked
        for allowed_peeled in (["-і"], ["-тер"]):
            self.assertFalse(
                guard.is_inflected_native_variant("тег", peeled_suffixes=allowed_peeled),
                f"Loanword 'тег' + {allowed_peeled} must remain unblocked",
            )

    def test_confirmed_and_social_loanwords_are_not_blocked(self):
        guard = RegressionGuard()
        allowed_loanwords = [
            "билет", "официант", "кассир", "клиент", "лаваш",
            "мастер", "ресторан", "салат", "салон",
            "адрес", "лимонад", "курьер", "сервис", "касса",
            "бонус", "донер", "пицца", "кофе", "суши", "такси",
            "чек", "пакет", "меню", "шеф", "кафе", "хостес",
            "администратор", "менеджер", "бариста", "терминал",
        ]
        for word in allowed_loanwords:
            self.assertFalse(guard.is_reserved_native(word), f"Loanword '{word}' must not be in RESERVED_NATIVE_ROOTS")
            self.assertFalse(
                guard.is_inflected_native_variant(word),
                f"Loanword '{word}' must not false-trigger is_inflected_native_variant()",
            )
            ok, reason = guard.validate_candidate(word)
            self.assertTrue(ok, f"Loanword '{word}' should pass validate_candidate(): {reason}")

        extra_non_blocked_loans = [
            "торт", "сайт", "бармен", "бургер", "вайб", "чилл", "донат", "краш", "кринж",
            "кола", "тег", "тип", "баг", "сап", "таз", "дан", "тен", "ден",
            "бартер", "медицина",
        ]
        for word in extra_non_blocked_loans:
            self.assertFalse(guard.is_reserved_native(word), f"Loanword '{word}' must not be reserved")
            self.assertFalse(guard.is_inflected_native_variant(word), f"Loanword '{word}' must not be blocked as inflected native")
            ok, reason = guard.validate_candidate(word)
            self.assertTrue(ok, f"Loanword '{word}' should pass validate_candidate(): {reason}")

        # "бал" and "кеш" must not trigger native root/variant blocking (only golden-sentence prefix sandbox)
        for word in ("бал", "кеш"):
            self.assertFalse(guard.is_reserved_native(word), f"Loanword '{word}' must not be reserved")
            self.assertFalse(
                guard.is_inflected_native_variant(word),
                f"Loanword '{word}' must not be blocked as inflected native",
            )
            ok, reason = guard.validate_candidate(word)
            self.assertFalse(ok)
            self.assertIn("Regression detected on sentence", reason)

    def test_pre2022_corpus_and_voicing_clipped_native_stems_are_blocked(self):
        guard = RegressionGuard()
        corpus_and_social_native = [
            "бір", "барлығ", "орн", "мектеб", "аяғ", "жауаб",
            "іске", "болады", "төлей", "жалп", "тағ", "қарапай",
            "нақ", "түсінбед", "дей", "адамның", "балалардың",
            "болм", "қазақстандағ", "мақтаған", "даналық", "құрмет",
            "болатын", "келетін", "жасайтын", "аталған", "жазылған", "берілген",
            "аралас", "достас", "достасты", "көмектес",
            "баламыз", "қаламыз", "үйіміз", "баланы", "қаланы", "көшені",
            "тиіс", "ішінде", "кезінде", "аясында", "алдын", "пайда",
            "толық", "қайта", "атап", "бастап", "әлеуметтік",
            "оның", "оны", "бұған", "бұдан", "бүгінгі", "пен",
            "жігіт", "жігіттер", "сату", "сатушы", "сатушылар", "күтуші",
            "сырт", "ұрпақ", "ұрпағы", "дайында", "дайындау",
        ]
        for stem in corpus_and_social_native:
            blocked = guard.is_reserved_native(stem) or guard.is_inflected_native_variant(stem)
            self.assertTrue(blocked, f"Expected corpus/voicing native stem '{stem}' to be blocked")
            ok, _ = guard.validate_candidate(stem)
            self.assertFalse(ok, f"Expected validate_candidate('{stem}') to reject native stem")

    def test_is_kazakh_row_requires_positive_signal(self):
        from scripts.build_native_stoplist import _is_kazakh_row

        self.assertFalse(_is_kazakh_row({"predicted_language": "", "contains_kaz_symbols": ""}))
        self.assertFalse(_is_kazakh_row({"predicted_language": "", "contains_kaz_symbols": "false"}))
        self.assertFalse(_is_kazakh_row({"predicted_language": "rus", "contains_kaz_symbols": "1"}))
        self.assertTrue(_is_kazakh_row({"predicted_language": "", "contains_kaz_symbols": "1"}))
        self.assertTrue(_is_kazakh_row({"predicted_language": "", "contains_kaz_symbols": "true"}))
        self.assertTrue(_is_kazakh_row({"predicted_language": "kaz", "contains_kaz_symbols": "0"}))
        self.assertTrue(_is_kazakh_row({"predicted_language": "kk", "contains_kaz_symbols": ""}))

    def test_causative_t_collision_roots_not_reserved(self):
        guard = RegressionGuard()
        for non_reserved in ("биле", "би", "сала", "сал", "клиен", "официан", "паке", "сай", "тор", "тег"):
            self.assertFalse(guard.is_reserved_native(non_reserved))
            self.assertFalse(guard.is_inflected_native_variant(non_reserved))

    def test_systemic_buffer_native_clipped_and_derivation_blocking(self):
        from src.auto_fst.overlay import COMMON_LOANWORD_ROOTS

        guard = RegressionGuard()
        must_block = [
            "берс", "жарт", "септік", "қызметкер", "қызметкерлер",
            "ара", "бөл", "негіз", "өнім", "өтін",
            "берд", "бермед", "көрд", "қалд", "жазд", "сұрад",
            "сыртқ", "бұрынғ", "кешег", "жоғарғ", "үшінш",
            "болш", "келш", "келг", "сөйлесу", "жұмысшы", "жұмысшылар",
            "жауапгершілік", "жауапгер", "жауапгерлер",
        ]
        for stem in must_block:
            blocked = guard.is_reserved_native(stem) or guard.is_inflected_native_variant(stem)
            self.assertTrue(blocked, f"Expected buffer native/clipped stem '{stem}' to be blocked")

        promoted_social = [
            "адрес", "барбершоп", "заказ", "кассир", "клиент", "лаваш",
            "лимонад", "мастер", "пост", "салат", "салон", "стил",
        ]
        must_allow = (
            [
                "суши", "души", "блогер", "бургер", "тег", "тип", "баг",
                "кола", "бартер", "апельсин",
            ]
            + promoted_social
            + sorted(COMMON_LOANWORD_ROOTS)
        )
        for loan in must_allow:
            self.assertFalse(guard.is_reserved_native(loan), f"Loanword '{loan}' must not be reserved")
            self.assertFalse(
                guard.is_inflected_native_variant(loan),
                f"Loanword '{loan}' must not trigger is_inflected_native_variant()",
            )

    def test_build_native_stoplist_rejects_holdout_benchmark_sources(self):
        from scripts.build_native_stoplist import validate_source_isolation

        with self.assertRaises(ValueError):
            validate_source_isolation([os.path.join("data", "kazai_bench_v2_test.csv")])

        with self.assertRaises(ValueError):
            validate_source_isolation([os.path.join("data", "kazai_bench_v2_cross_domain.json")])

        bench_test = os.path.join(
            PROJECT_ROOT,
            "data",
            "kazai_bench_v2_test.csv",
        )
        if os.path.isfile(bench_test):
            with open(bench_test, "rb") as src, tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
                tmp.write(src.read())
                tmp_path = tmp.name
            try:
                with self.assertRaises(ValueError):
                    validate_source_isolation([tmp_path])
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)


if __name__ == '__main__':
    unittest.main()
