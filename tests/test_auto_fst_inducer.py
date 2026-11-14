"""Unit tests for AutoFSTInducer, recursive slot parsing, and corpus-level paradigm induction."""

import unittest
from src.auto_fst.inducer import AutoFSTInducer, InductionResult

class TestAutoFSTInducer(unittest.TestCase):
    def setUp(self):
        self.inducer = AutoFSTInducer()

    def test_slang_verbalizer_induction(self):
        res = self.inducer.induce_stem("вайбтаған")
        self.assertIsNotNone(res)
        self.assertEqual(res.stem, "вайб")
        self.assertIn("та", res.suffixes)
        self.assertIn("ған", res.suffixes)
        self.assertEqual(res.harmony, "hard")
        self.assertEqual(res.coda, "voiced")

    def test_soft_slang_induction(self):
        res = self.inducer.induce_stem("чиллдедік")
        self.assertIsNotNone(res)
        self.assertEqual(res.stem, "чилл")
        self.assertEqual(res.harmony, "soft")
        self.assertEqual(res.coda, "voiced")

    def test_voiceless_coda_induction(self):
        res = self.inducer.induce_stem("донаттау")
        self.assertIsNotNone(res)
        self.assertEqual(res.stem, "донат")
        self.assertEqual(res.coda, "voiceless")

    def test_noun_possessive_case_induction(self):
        res = self.inducer.induce_stem("крашыма")
        self.assertIsNotNone(res)
        self.assertEqual(res.stem, "краш")
        self.assertIn("ым", res.suffixes)
        self.assertIn("а", res.suffixes)

    def test_russian_layout_suffix_slang_induction(self):
        # 'вайбтаган' typed on Russian keyboard with 'г' instead of 'ғ'
        res = self.inducer.induce_stem("вайбтаган")
        self.assertIsNotNone(res)
        self.assertEqual(res.stem, "вайб")
        self.assertIn("та", res.suffixes)
        self.assertIn("ған", res.suffixes)

    def test_gibberish_and_short_word_rejection(self):
        self.assertIsNone(self.inducer.induce_stem("12345"))
        self.assertIsNone(self.inducer.induce_stem("ббб"))
        self.assertIsNone(self.inducer.induce_stem("asdfgh"))
        self.assertIsNone(self.inducer.induce_stem(""))

    def test_multi_stack_suffix_chain_induction(self):
        # 3-stack suffix: донат + тар + ымыз + дан
        res = self.inducer.induce_stem("донаттарымыздан")
        self.assertIsNotNone(res)
        self.assertEqual(res.stem, "донат")
        self.assertEqual(res.suffixes, ["тар", "ымыз", "дан"])

    def test_mixed_script_hyphenated_token_induction(self):
        res_ai = self.inducer.induce_stem("AI-дың")
        self.assertIsNotNone(res_ai)
        self.assertEqual(res_ai.stem, "AI")
        self.assertEqual(res_ai.suffixes, ["дың"])

        res_gpt = self.inducer.induce_stem("ChatGPT-мен")
        self.assertIsNotNone(res_gpt)
        self.assertEqual(res_gpt.stem, "ChatGPT")
        self.assertEqual(res_gpt.suffixes, ["мен"])

    def test_corpus_level_paradigm_induction(self):
        texts = [
            "Бүгін кешке достармен қатты вайбтадық.",
            "Мына ойынның вайбы өте ерекше болды."
        ]
        inductions = self.inducer.induce_from_corpus(texts, min_paradigm_size=2)
        stems = [ind.stem for ind in inductions]
        self.assertIn("вайб", stems)
        vib_ind = next(ind for ind in inductions if ind.stem == "вайб")
        self.assertGreaterEqual(vib_ind.confidence, 0.99)

    def test_possessive_sy_si_boundary_and_compound_chains_social_loanwords(self):
        # Consonant-final 'с' stem (`адрес`) must NOT slice `'с'` into `'-сі'` (`адре`)
        adres_forms = [
            "адресі", "адреске", "адресті", "адрестен",
            "адресте", "адресімен", "адресін", "адресімді",
        ]
        for tok in adres_forms:
            stem, chain = self.inducer._peel_longest_chain(tok)
            self.assertEqual(stem, "адрес", f"Token '{tok}' should peel to 'адрес', got '{stem}'")
            self.assertTrue(chain, f"Token '{tok}' should return non-empty peeled chain")
            res = self.inducer.induce_stem(tok)
            self.assertIsNotNone(res, f"induce_stem('{tok}') should succeed")
            self.assertEqual(res.stem, "адрес")

        # Additional 'с'-final disambiguation cases (native & loanword)
        s_final_cases = {
            "жұмысы": "жұмыс",
            "тапсырысы": "тапсырыс",
            "сервисі": "сервис",
            "бонусы": "бонус",
        }
        for tok, expected_stem in s_final_cases.items():
            stem, _chain = self.inducer._peel_longest_chain(tok)
            self.assertEqual(stem, expected_stem, f"Token '{tok}' should peel to '{expected_stem}', got '{stem}'")
            res = self.inducer.induce_stem(tok)
            self.assertIsNotNone(res)
            self.assertEqual(res.stem, expected_stem)

        # Vowel-final stems (`касса`, `кафе`, `такси`, `машина`, `витрина`) MUST still peel `'-сы/-сі'` cleanly
        kassa_forms = ["кассасы", "кассада", "кассаға", "кассадан", "кассадағы"]
        for tok in kassa_forms:
            stem, _chain = self.inducer._peel_longest_chain(tok)
            self.assertEqual(stem, "касса", f"Token '{tok}' should peel to 'касса', got '{stem}'")

        vowel_loan_cases = {
            "кафесі": "кафе",
            "кофесі": "кофе",
            "таксисі": "такси",
            "сушисі": "суши",
            "машинасы": "машина",
            "витринасы": "витрина",
        }
        for tok, expected_stem in vowel_loan_cases.items():
            stem, _chain = self.inducer._peel_longest_chain(tok)
            self.assertEqual(stem, expected_stem, f"Token '{tok}' should peel to '{expected_stem}', got '{stem}'")

        # Compound plural+case/possessive chains must collapse `клиенттер*` -> `клиент`
        klient_forms = [
            "клиенттер", "клиенттерге", "клиенттерді",
            "клиенттерден", "клиенттермен", "клиенттеріміз",
        ]
        for tok in klient_forms:
            stem, _chain = self.inducer._peel_longest_chain(tok)
            self.assertEqual(stem, "клиент", f"Token '{tok}' should peel to 'клиент', got '{stem}'")

        # Devoiced loanword coda (`лимонад`) + plural/case chains
        limonad_forms = ["лимонадтан", "лимонадқа", "лимонадты", "лимонадтары", "лимонадтарын"]
        for tok in limonad_forms:
            stem, _chain = self.inducer._peel_longest_chain(tok)
            self.assertEqual(stem, "лимонад", f"Token '{tok}' should peel to 'лимонад', got '{stem}'")

    def test_bare_loanwords_not_falsely_sliced_and_batch_consonant_stems(self):
        bare_loans = [
            "машина", "витрина", "лимонад", "терминал", "администратор",
            "менеджер", "ресторан", "официант", "кассир", "пакет",
            "билет", "салат", "салон", "мастер", "кафе", "кофе", "такси", "суши",
        ]
        for word in bare_loans:
            stem, chain = self.inducer._peel_longest_chain(word)
            self.assertEqual(stem, word, f"Bare loanword '{word}' was sliced to '{stem}' ({chain})")
            self.assertEqual(chain, [], f"Bare loanword '{word}' should have empty peeled chain, got {chain}")
            self.assertIsNone(self.inducer.induce_stem(word), f"Bare loanword '{word}' must return None from induce_stem")

        for inflected_master in ("мастерге", "мастердің"):
            stem, _ = self.inducer._peel_longest_chain(inflected_master)
            self.assertEqual(stem, "мастер", f"'{inflected_master}' must peel to 'мастер', got '{stem}'")

        # Batch consonant stem reinforcement for '-а'-final 'с'-stems like ананас
        tokens = [
            "ананас", "ананасты", "ананасы",
            "сияқты", "сияқтан", "әдемі", "әдеміге", "болған", "болғаны",
        ]
        results = self.inducer.induce_from_tokens(tokens, min_paradigm_size=2)
        induced_stems = {r.stem for r in results}
        self.assertIn("ананас", induced_stems)
        self.assertNotIn("анана", induced_stems)
        for blocked in ("сияқ", "әдем", "болғ"):
            self.assertNotIn(blocked, induced_stems)


if __name__ == '__main__':
    unittest.main()
