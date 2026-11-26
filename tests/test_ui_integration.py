# -*- coding: utf-8 -*-
"""
Tests for ui/app.py:
Academic 3-Tabbed Gradio Explainability Dashboard Integration.

Verifies:
- 3 Dedicated academic tabs (Detection & Explainability, Morphological FST Lab, Methodology)
- 6 Quick-sample pills horizontally placed and correctly wired
- Horizontal confidence progress meter with percentage display
- Dynamic linguistic reasoning bullets
- Tab 2 Morphological FST Lab parsing and 8-column decomposition table
- Tab 3 Academic methodology (Kaz-MAGE 2x2 matrix, empirical results, mathematical formulation, credits)
- Bilingual toggle updating all components cleanly
- Mandatory Zero Emoji presence across all UI text, badges, tabs, and HTML
- Strict XSS sanitization
"""

import unittest
import tempfile
import os
import re
import gradio as gr

from ui.app import (
    create_app,
    handle_analyze_document,
    handle_sentence_select,
    handle_fst_parse,
    handle_preset_change,
    handle_file_upload,
    handle_verify_document,
    switch_ui_language,
    render_hero_html,
    render_legend_html,
    render_methodology_markdown,
    extract_detailed_morphemes,
    OfflineHeuristicDetector,
    QUICK_SAMPLES,
    I18N
)
from ui.highlighting import (
    render_confidence_meter,
    render_fst_decomposition_table,
    render_trust_summary_card,
    render_claims_verification_table
)
from ui.presets import (
    get_preset_choices,
    get_preset_text,
    VERIFICATION_PRESET_SAMPLES,
    get_verification_preset_choices,
    get_verification_preset_text
)


class TestUiIntegration(unittest.TestCase):

    def test_gradio_app_structure_and_components(self):
        """Verifies Gradio Blocks app initializes with title and expected structure."""
        demo = create_app(load_model=False)
        self.assertIsNotNone(demo)
        self.assertIsInstance(demo, gr.Blocks)
        self.assertEqual(demo.title, "Kazakh AI-Text Detector & Explainability UI")

    def test_offline_heuristic_detector(self):
        """Verifies defensive offline heuristic detector on human and AI text."""
        detector = OfflineHeuristicDetector()

        # Human text
        human_text = "Бұл менің сүйікті дүкенімнен сатып алған тауарым. Сапасы өте керемет, жеткізу жылдам болды."
        res_human = detector.predict_document(human_text)
        self.assertEqual(res_human.verdict, "Authentic Human")
        self.assertLess(res_human.document_ai_probability, 0.40)
        self.assertEqual(res_human.ai_content_ratio, 0.0)

        # AI text
        ai_text = "Қорытындылай келе, бұл құбылыс заманауи қоғам үшін ерекше маңызды рөл атқарады. Осыған орай, жүйелі түрде талдау жасау қажет."
        res_ai = detector.predict_document(ai_text)
        self.assertGreaterEqual(res_ai.document_ai_probability, 0.40)

    def test_handle_analyze_document_empty(self):
        """Verifies empty input handling returns awaiting badges, empty confidence meter, and clean heatmap."""
        detector = OfflineHeuristicDetector()
        # Default English
        (
            exec_card_html,
            bullets_md,
            heatmap_html,
            dropdown_update,
            sentence_text,
            gate_html,
            morpheme_html,
            raw_sents_state
        ) = handle_analyze_document("", detector)

        self.assertIn("executive-summary-card", exec_card_html)
        self.assertIn("[AWAITING INPUT]", exec_card_html)
        self.assertIn("0.0%", exec_card_html)
        self.assertEqual(bullets_md, "")
        self.assertIn("No text entered or document is empty.", heatmap_html)
        self.assertEqual(raw_sents_state, [])

        # Explicit Kazakh
        *_, kz_heatmap, _, _, _, _, _ = handle_analyze_document("", detector, lang_choice="kz")
        self.assertIn("Мәтін енгізілмеді", kz_heatmap)

    def test_handle_analyze_document_with_human_text(self):
        """Verifies analysis of authentic human text produces authentic status badge, confidence meter, and bullets."""
        detector = OfflineHeuristicDetector()
        text = "Бұл бірінші қазақша сөйлем. Ал бұл екінші сөйлем болып табылады."
        # Default English
        (
            exec_card_html,
            bullets_md,
            heatmap_html,
            dropdown_update,
            sentence_text,
            gate_html,
            morpheme_html,
            raw_sents_state
        ) = handle_analyze_document(text, detector)

        self.assertIn("executive-summary-card", exec_card_html)
        self.assertIn("badge-human", exec_card_html)
        self.assertNotIn("[======", exec_card_html)
        self.assertIn("kaz-sentence", heatmap_html)
        self.assertEqual(len(raw_sents_state), 2)
        self.assertIn("words", exec_card_html.lower())
        self.assertIn("sentences", exec_card_html.lower())
        # Linguistic reasoning bullets present
        self.assertTrue(len(bullets_md) > 0)
        self.assertTrue(bullets_md.startswith("- "))

        # Explicit Kazakh
        kz_exec, kz_bullets, _, _, _, _, _, _ = handle_analyze_document(text, detector, lang_choice="kz")
        self.assertIn("сөз", kz_exec)
        self.assertIn("сөйлем", kz_exec)

    def test_handle_analyze_document_with_ai_text(self):
        """Verifies analysis of AI text produces [MACHINE-GENERATED] badge and high confidence meter."""
        detector = OfflineHeuristicDetector()
        ai_sample = QUICK_SAMPLES["pill_3"]["text"]
        # Default English
        (
            exec_card_html,
            bullets_md,
            heatmap_html,
            dropdown_update,
            sentence_text,
            gate_html,
            morpheme_html,
            raw_sents_state
        ) = handle_analyze_document(ai_sample, detector)

        self.assertIn("badge-ai", exec_card_html)
        self.assertIn("meter-ai", exec_card_html)
        self.assertTrue("99.9%" in exec_card_html or "100.0%" in exec_card_html)
        self.assertTrue(len(bullets_md) > 0)
        self.assertIn("formulaic", bullets_md.lower())

        # Explicit Kazakh
        _, kz_bullets, _, _, _, _, _, _ = handle_analyze_document(ai_sample, detector, lang_choice="kz")
        self.assertIn("формулалық", kz_bullets.lower())

    def test_handle_sentence_select(self):
        """Verifies selecting a sentence updates text, gate bar, and morpheme table."""
        detector = OfflineHeuristicDetector()
        text = "Қазақстанның астанасы — Астана қаласы."
        *_, raw_sents_state = handle_analyze_document(text, detector)

        sent_text, gate_html, morph_html = handle_sentence_select(0, raw_sents_state)
        self.assertIn("Қазақстанның", sent_text)
        self.assertIn("gate-bar-container", gate_html)
        self.assertIn("fst-table", morph_html)

    def test_quick_sample_pills_wired(self):
        """Verifies all 6 quick-sample pills are defined with valid Kazakh text and expected verdicts."""
        self.assertEqual(len(QUICK_SAMPLES), 6)
        expected_pills = ["pill_1", "pill_2", "pill_3", "pill_4", "pill_5", "pill_6"]
        detector = OfflineHeuristicDetector()

        for pill_id in expected_pills:
            self.assertIn(pill_id, QUICK_SAMPLES)
            sample = QUICK_SAMPLES[pill_id]
            self.assertIn("title_kz", sample)
            self.assertIn("title_en", sample)
            self.assertIn("text", sample)
            self.assertIn("expected_verdict", sample)
            self.assertGreater(len(sample["text"].strip()), 25)

            # Test classification matches expected verdict category
            res = detector.predict_document(sample["text"])
            expected = sample["expected_verdict"]
            if expected == "Authentic Human":
                self.assertEqual(res.verdict, "Authentic Human")
            elif expected == "Machine-Generated":
                self.assertEqual(res.verdict, "Machine-Generated")
            elif "Partially" in expected or "Hybrid" in expected:
                self.assertIn(res.verdict, ["Partially AI", "Machine-Generated"])

    def test_handle_fst_lab_parse(self):
        """Verifies Tab 2 Morphological FST Lab parsing and 8-column decomposition table."""
        detector = OfflineHeuristicDetector()
        text = "Қазақстанның қалаларында тұратын адамдармен сөйлестім."
        gate_html, table_html = handle_fst_parse(text, detector=detector, lang_choice="kz")

        self.assertIn("gate-bar-container", gate_html)
        self.assertIn("fst-table", table_html)
        self.assertIn("Сөз (Word)", table_html)
        self.assertIn("Түбір (Root)", table_html)
        self.assertIn("Сөз табы (POS)", table_html)
        self.assertIn("Септік (Case)", table_html)
        self.assertIn("Көптік (Plural)", table_html)
        self.assertIn("Шақ (Tense)", table_html)
        self.assertIn("Жұрнақ тізбегі (Suffix Chain)", table_html)
        self.assertIn("Қазақстанның", table_html)

        # Verify accurate deep root extraction for complex verbalized word: қанағаттанбаған -> қанағат
        _, qan_table = handle_fst_parse("қанағаттанбаған", detector=detector, lang_choice="en")
        self.assertIn("қанағат", qan_table)
        self.assertIn("-тан (VERB.DERIV)", qan_table)
        self.assertIn("-ба (NEG)", qan_table)
        self.assertIn("-ған (PAST.PART)", qan_table)

        # Verify empty input handling
        empty_gate, empty_table = handle_fst_parse("", detector=detector, lang_choice="kz")
        self.assertIn("gate-bar-container", empty_gate)
        self.assertIn("Морфологиялық талдау деректері жоқ", empty_table)

    def test_extract_detailed_morphemes_xss(self):
        """Verifies XSS sanitization in detailed morpheme extraction and table rendering."""
        malicious = "<script>alert('fst_xss')</script> <img src=x onerror=1>"
        breakdowns = extract_detailed_morphemes(malicious)
        table_html = render_fst_decomposition_table(breakdowns, lang="kz")

        self.assertNotIn("<script>", table_html)
        self.assertNotIn("<img", table_html)
        self.assertNotIn("alert('fst_xss')", table_html)

        # Direct table rendering with malicious tags across all columns
        raw_xss_data = [{
            "word": "<script>evil</script>",
            "root": "<b>root</b>",
            "pos": "<i>pos</i>",
            "case": "<span class='case'>-дан</span>",
            "plural": "<a href='evil'>-лар</a>",
            "tense": "<script>-ған</script>",
            "person": "<img src=x>-мын",
            "suffix_chain": "<iframe src='bad'></iframe>"
        }]
        safe_html = render_fst_decomposition_table(raw_xss_data, lang="kz")
        self.assertNotIn("<script>", safe_html)
        self.assertNotIn("<b>", safe_html)
        self.assertNotIn("<i>", safe_html)
        self.assertNotIn("<span class='case'>", safe_html)
        self.assertNotIn("<a ", safe_html)
        self.assertNotIn("<img", safe_html)
        self.assertNotIn("<iframe", safe_html)
        self.assertIn("&lt;script&gt;evil&lt;/script&gt;", safe_html)
        self.assertIn("&lt;b&gt;root&lt;/b&gt;", safe_html)
        self.assertIn("&lt;iframe src=&#x27;bad&#x27;&gt;&lt;/iframe&gt;", safe_html)

    def test_confidence_meter_rendering(self):
        """Verifies publication-grade horizontal confidence meter rendering with zero emojis."""
        # 1. High AI
        meter_ai = render_confidence_meter(0.9985, "[MACHINE-GENERATED]", lang="kz")
        self.assertIn("99.9%", meter_ai)
        self.assertIn("meter-ai", meter_ai)
        self.assertNotIn("[======", meter_ai)
        self.assertIn("confidence-track", meter_ai)
        self.assertIn("[MACHINE-GENERATED]", meter_ai)

        # 2. Borderline / Amber
        meter_amber = render_confidence_meter(0.552, "[PARTIALLY AI / HYBRID]", lang="en")
        self.assertIn("55.2%", meter_amber)
        self.assertIn("meter-amber", meter_amber)
        self.assertIn("AI Confidence Level", meter_amber)

        # 3. Authentic Human
        meter_human = render_confidence_meter(0.042, "[AUTHENTIC HUMAN]", lang="kz")
        self.assertIn("4.2%", meter_human)
        self.assertIn("meter-human", meter_human)
        self.assertIn("AI Сенімділік Деңгейі", meter_human)

        # 4. None / Clamping
        meter_none = render_confidence_meter(None, lang="kz")
        self.assertIn("0.0%", meter_none)

        meter_over = render_confidence_meter(1.5, lang="kz")
        self.assertIn("100.0%", meter_over)

        # 5. XSS escaping on verdict tag
        meter_xss = render_confidence_meter(0.5, "<script>alert(1)</script>", lang="kz")
        self.assertNotIn("<script>", meter_xss)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", meter_xss)

    def test_methodology_tab_content(self):
        """Verifies Tab 3 contains Kaz-MAGE 2x2 matrix, empirical table, gated formula, and credits."""
        for lang in ["kz", "en"]:
            md = render_methodology_markdown(lang)
            # Kaz-MAGE 2x2 Matrix
            self.assertIn("Kaz-MAGE", md)
            self.assertIn("Q1", md)
            self.assertIn("Q2", md)
            self.assertIn("Q3", md)
            self.assertIn("Q4", md)
            # Empirical results
            self.assertIn("0.9996", md)
            self.assertIn("0.9997", md)
            self.assertIn("0.7812", md)
            self.assertIn("0.9253", md)
            self.assertIn("0.5762", md)
            self.assertIn("0.9980", md)
            self.assertIn("0.6231", md)
            self.assertIn("1.0000", md)
            # Mathematical formulation
            self.assertIn(r"\mathbf{h}", md)
            self.assertIn(r"\mathbf{g}", md)
            self.assertIn(r"\mathbf{h}_{\text{sem}}", md)
            self.assertIn(r"\mathbf{h}_{\text{morph}}", md)
            self.assertIn(r"\sigma", md)
            # Topic 3 Factual Verification & Trust Matrix
            if lang == "en":
                self.assertIn("Factual Verification", md)
                self.assertIn("Four-Quadrant Trust Matrix", md)
            else:
                self.assertIn("Деректі Тексеру", md)
                self.assertIn("Сенім Матрицасы", md)
            self.assertIn(r"\text{Risk}", md)
            self.assertIn("100.00%", md)
            self.assertIn("66.67%", md)
            self.assertIn("56.74%", md)
            self.assertIn("56.03%", md)
            self.assertIn("KazAI-Bench v2", md)

            # Institutional Attribution
            self.assertNotIn("Project Credits", md)
            self.assertNotIn("Жоба Авторлары", md)
            self.assertNotIn("Da Lei", md)

    def test_language_switch(self):
        """Verifies switching language updates all pills, labels, methodology, and placeholders across 5 tabs."""
        en_outputs = switch_ui_language("English")
        self.assertIsInstance(en_outputs, tuple)
        self.assertEqual(len(en_outputs), 63)

        # Verify English strings in key positions
        quick_samples_en = en_outputs[0]
        self.assertIn("Quick Benchmark Samples", quick_samples_en)

        exec_card_en = en_outputs[13]
        self.assertIn("Document Analysis Executive Summary", exec_card_en)

        methodology_en = en_outputs[34]
        self.assertIn("Benchmark & Academic Methodology", methodology_en)
        self.assertIn("Scientific Significance", methodology_en)

        # Tab 4 verification strings in English
        verify_hero_en = en_outputs[35]
        self.assertIn("Evidence-Grounded Factual Verification", verify_hero_en)
        verify_samples_en = en_outputs[37]
        self.assertIn("Four-Quadrant Demonstration Samples", verify_samples_en)

        # Tab 5 Auto-FST strings in English
        autofst_hero_en = en_outputs[49]
        self.assertIn("Adaptive Neuro-Symbolic Morphology", autofst_hero_en)

        # Switch back to Kazakh
        kz_outputs = switch_ui_language("Қазақша")
        self.assertEqual(len(kz_outputs), 63)
        quick_samples_kz = kz_outputs[0]
        self.assertIn("Жылдам сынақ үлгілері", quick_samples_kz)

        exec_card_kz = kz_outputs[13]
        self.assertIn("Құжатты Сараптаудың Қорытындысы", exec_card_kz)

        verify_hero_kz = kz_outputs[35]
        self.assertIn("Деректі Тексеру", verify_hero_kz)

        autofst_hero_kz = kz_outputs[49]
        self.assertIn("Бейімделгіш Нейро-Символдық Морфология", autofst_hero_kz)


    def test_zero_emoji_constraint_across_ui(self):
        """
        MANDATORY ZERO EMOJI AUDIT:
        Asserts that NO decorative emojis exist anywhere in tab titles, hero banners,
        badges, legend, methodology, pills, I18N dictionary, or confidence meter.
        """
        # Regex matching common unicode emojis (pictographs, symbols, flags, supplemental)
        emoji_pattern = re.compile(
            r'[\U00010000-\U0010ffff\u2600-\u26ff\u2700-\u27bf\ufe0f]',
            flags=re.UNICODE
        )

        # 1. Audit I18N dictionaries
        for lang_key, d in I18N.items():
            for key, val in d.items():
                if isinstance(val, str):
                    matches = emoji_pattern.findall(val)
                    self.assertEqual(
                        matches, [],
                        f"Found emoji {matches} in I18N[{lang_key}][{key}]: {val}"
                    )

        # 2. Audit rendered HTML strings
        for lang in ["kz", "en"]:
            hero = render_hero_html(lang)
            self.assertEqual(emoji_pattern.findall(hero), [], f"Emoji found in render_hero_html({lang})")

            legend = render_legend_html(lang)
            self.assertEqual(emoji_pattern.findall(legend), [], f"Emoji found in render_legend_html({lang})")

            method = render_methodology_markdown(lang)
            self.assertEqual(emoji_pattern.findall(method), [], f"Emoji found in render_methodology_markdown({lang})")

            meter = render_confidence_meter(0.9985, "[MACHINE-GENERATED]", lang)
            self.assertEqual(emoji_pattern.findall(meter), [], f"Emoji found in render_confidence_meter({lang})")

        # 3. Audit quick sample pill labels
        for pill_id, sample in QUICK_SAMPLES.items():
            self.assertEqual(emoji_pattern.findall(sample["title_kz"]), [])
            self.assertEqual(emoji_pattern.findall(sample["title_en"]), [])

        # 4. Audit handle_analyze_document outputs
        detector = OfflineHeuristicDetector()
        res_tuple = handle_analyze_document("Сынақ мәтіні", detector, "kz")
        for item in res_tuple:
            if isinstance(item, str):
                self.assertEqual(
                    emoji_pattern.findall(item), [],
                    f"Emoji found in handle_analyze_document output: {item[:60]}"
                )

    def test_handle_preset_change(self):
        """Verifies preset sample selection populates text and metadata."""
        choices = get_preset_choices()
        self.assertGreater(len(choices), 0)
        first_choice = choices[0]
        # Default English
        text_out, meta_out = handle_preset_change(first_choice)
        expected_text = get_preset_text(first_choice)
        self.assertEqual(text_out, expected_text)
        self.assertIn("Domain:", meta_out)

        # Explicit Kazakh
        _, meta_kz = handle_preset_change(first_choice, lang_choice="kz")
        self.assertIn("Домен:", meta_kz)

    def test_handle_file_upload(self):
        """Verifies file ingestion returns extracted text and clean status without emojis."""
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False, mode="w", encoding="utf-8") as f:
            f.write("Жүктелген файлдағы қазақша мәтін үлгісі.")
            tmp_path = f.name
        try:
            # Default English
            text_out, status_out = handle_file_upload(tmp_path)
            self.assertEqual(text_out, "Жүктелген файлдағы қазақша мәтін үлгісі.")
            self.assertIn("File loaded successfully", status_out)
            self.assertNotIn("\u2705", status_out)

            # Explicit Kazakh
            _, status_kz = handle_file_upload(tmp_path, lang_choice="kz")
            self.assertIn("сәтті жүктелді", status_kz)
            self.assertNotIn("\u2705", status_kz)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_handle_verify_document(self):
        """Verifies Tab 4 factual verification and 4-quadrant trust card rendering."""
        # 1. Empty input
        card_empty, tbl_empty = handle_verify_document("", lang_choice="en")
        self.assertIn("Awaiting Verification", card_empty)
        self.assertIn("No atomic claims extracted", tbl_empty)

        card_empty_kz, tbl_empty_kz = handle_verify_document("", lang_choice="kz")
        self.assertIn("Деректерді тексеру күтілуде", card_empty_kz)
        self.assertIn("тексерілген атомдық мәлімдемелер жоқ", tbl_empty_kz)

        # 2. Quadrant 1: Verified Human Fact
        q1_text = get_verification_preset_text("Quadrant 1: Verified Human Fact")
        card_q1, tbl_q1 = handle_verify_document(q1_text, lang_choice="en")
        self.assertIn("Verified Human Fact", card_q1)
        self.assertIn("lvl-verified-human", card_q1)
        self.assertIn("SUPPORTED", tbl_q1)
        self.assertIn("claims-table", tbl_q1)

        # 3. Quadrant 2: Human Misinformation
        q2_text = get_verification_preset_text("Quadrant 2: Human Misinformation")
        card_q2, tbl_q2 = handle_verify_document(q2_text, lang_choice="en")
        self.assertIn("Human Misinformation", card_q2)
        self.assertIn("lvl-human-misinfo", card_q2)
        self.assertIn("REFUTED", tbl_q2)

        # 4. Quadrant 3: Accurate AI Synthesis
        q3_text = get_verification_preset_text("Quadrant 3: Accurate AI Synthesis")
        card_q3, tbl_q3 = handle_verify_document(q3_text, lang_choice="en")
        self.assertIn("Accurate AI Synthesis", card_q3)
        self.assertIn("lvl-ai-synthesis", card_q3)
        self.assertIn("SUPPORTED", tbl_q3)

        # 5. Quadrant 4: Hallucinatory AI Disinformation
        q4_text = get_verification_preset_text("Quadrant 4: Hallucinatory AI Disinformation")
        card_q4, tbl_q4 = handle_verify_document(q4_text, lang_choice="en")
        self.assertIn("Hallucinatory AI Disinformation", card_q4)
        self.assertIn("lvl-ai-disinfo", card_q4)




    def test_generator_profile_card_rendering_and_xss_safety(self):
        """Verifies Phase 2 forensic generator fingerprint card renders known, OOD, and XSS inputs safely."""
        from ui.highlighting import render_generator_profile_card

        known_prof = {
            "predicted_family": "DeepSeek-R1",
            "archetype_label": "Analytical Reasoning LLM",
            "is_unseen_generator": False,
            "confidence": 0.84,
            "ood_distance": 0.92,
            "ood_threshold": 2.15,
            "dominant_traits": [
                "Deductive/analytical reasoning lexicon (0.24/word)",
                "<script>alert(1)</script>",
            ],
        }
        html_known = render_generator_profile_card(known_prof, lang="en")
        self.assertIn("DeepSeek-R1", html_known)
        self.assertIn("Analytical Reasoning LLM", html_known)
        self.assertNotIn("<script>", html_known)
        self.assertIn("&lt;script&gt;", html_known)

        ood_prof = {
            "predicted_family": "Unseen / Out-of-Distribution LLM",
            "archetype_label": "Unseen Cross-Lingual / OOD LLM",
            "is_unseen_generator": True,
            "confidence": 0.91,
            "ood_distance": 2.68,
            "ood_threshold": 2.15,
            "dominant_traits": ["Elevated cross-lingual calque rate (0.67/sent)"],
        }
        html_ood = render_generator_profile_card(ood_prof, lang="en")
        self.assertIn("UNSEEN / OOD GENERATOR", html_ood)
        self.assertIn("2.68", html_ood)

    def test_phase3_linguistic_fingerprint_panel_and_full_pipeline(self):
        """Verifies Phase 3 SVG radar/deviation panel, anomaly badges, bilingual text, XSS safety, and zero emojis."""
        import xml.etree.ElementTree as ET
        from ui.app import (
            QUICK_SAMPLES,
            generate_audit_markdown,
            render_linguistic_fingerprint_panel,
            run_full_analysis_logic,
        )

        emoji_pattern = re.compile(r"[𐀀-􏿿☀-⛿✀-➿️]")

        # 1. Empty state rendering
        empty_html = render_linguistic_fingerprint_panel("", lang="en")
        self.assertIn("fingerprint-panel-card", empty_html)
        self.assertIsNone(emoji_pattern.search(empty_html))

        # 2. Machine-generated preset rendering (EN and KZ)
        ai_text = QUICK_SAMPLES["pill_3"]["text"]
        ai_prof = {
            "predicted_family": "Sherkala-8B",
            "archetype_label": "Sovereign Kazakh Encyclopedic LLM",
            "is_unseen_generator": False,
        }
        panel_en = render_linguistic_fingerprint_panel(ai_text, lang="en", generator_profile=ai_prof)
        panel_kz = render_linguistic_fingerprint_panel(ai_text, lang="kz", generator_profile=ai_prof)

        self.assertIn("<svg", panel_en)
        self.assertIn("<polygon", panel_en)
        self.assertIn("Excessive Analytic Copula", panel_en)
        self.assertIn("Sherkala-8B", panel_en)
        self.assertIn("Шамадан тыс көмекші етістік", panel_kz)
        self.assertIsNone(emoji_pattern.search(panel_en))
        self.assertIsNone(emoji_pattern.search(panel_kz))

        # Extract embedded SVGs and assert valid XML
        svg_blocks = re.findall(r"<svg[\s\S]*?</svg>", panel_en)
        self.assertEqual(len(svg_blocks), 2)
        for svg_block in svg_blocks:
            ET.fromstring(svg_block)

        # 3. XSS injection resilience via malicious generator_profile predicted_family
        xss_prof = {"predicted_family": "<script>alert(1)</script>"}
        panel_xss = render_linguistic_fingerprint_panel(ai_text, lang="en", generator_profile=xss_prof)
        self.assertNotIn("<script>", panel_xss)

        # 4. Full pipeline dictionary + Markdown audit integration
        full_res = run_full_analysis_logic(
            text=ai_text,
            autofst_enabled=True,
            verifier_enabled=False,
            current_lang="English",
        )
        self.assertIn("fingerprint_panel", full_res)
        self.assertIn("pattern_probe", full_res)
        self.assertIn("<svg", full_res["fingerprint_panel"])

        audit_md = generate_audit_markdown(full_res, source_text=ai_text)
        self.assertIn("Deep Morphosyntactic Pattern Probe", audit_md)
        self.assertIn("Chain Length Entropy", audit_md)
        self.assertIsNone(emoji_pattern.search(audit_md))


if __name__ == "__main__":
    unittest.main()
