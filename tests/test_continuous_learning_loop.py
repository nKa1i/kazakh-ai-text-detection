# -*- coding: utf-8 -*-
"""
tests/test_continuous_learning_loop.py: Comprehensive unit and integration test suite
for Track 1 Automated Continuous Learning Loop (Persistent Sentinel Buffer,
DynamicFSTOverlay Auto-Loading/Hot-Reload, Dynamic Gate Adaptation, Shadow Benchmark
Quarantine, and Before-vs-After Continuous Learning Evaluation).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import unittest

from src.auto_fst.overlay import DynamicFSTOverlay
from src.auto_fst.guard import RegressionGuard


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u26ff\u2700-\u27bf\ufe0f]")


class TestTask1OverlayAutoLoadAndHotReload(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.lexicon_path = os.path.join(self.tmpdir.name, "discovered_lexicon.json")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_overlay_auto_loads_discovered_lexicon_on_init(self):
        payload = {
            "version": "1.0.0",
            "roots": {
                "мазақ": {
                    "harmony": "hard",
                    "coda": "voiceless",
                    "origin": "threads_sentinel",
                }
            },
        }
        with open(self.lexicon_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        overlay = DynamicFSTOverlay(lexicon_path=self.lexicon_path, auto_load_discovered=True)
        self.assertIn("мазақ", overlay.custom_lexicon)
        self.assertIn("мазақ", overlay.loanword_roots)
        segmented = overlay.analyze_and_segment("Олар бізді мазақтап күлді")
        self.assertIn("мазақ -та -п", segmented)

    def test_overlay_hot_reload_and_corrupted_json_resilience(self):
        overlay = DynamicFSTOverlay(lexicon_path=self.lexicon_path, auto_load_discovered=False)
        self.assertNotIn("официант", overlay.custom_lexicon)

        # Write corrupted JSON first -> should return 0 and not crash
        with open(self.lexicon_path, "w", encoding="utf-8") as f:
            f.write("{corrupted_json: [1, 2")
        loaded_corrupt = overlay.reload_discovered_lexicon()
        self.assertEqual(loaded_corrupt, 0)

        # Write valid lexicon and hot-reload
        writer_overlay = DynamicFSTOverlay(lexicon_path=self.lexicon_path, auto_load_discovered=False)
        writer_overlay.register_root("официант", {"harmony": "hard", "coda": "voiceless"})
        writer_overlay.save_to_json(self.lexicon_path)

        loaded_valid = overlay.reload_discovered_lexicon()
        self.assertEqual(loaded_valid, 1)
        self.assertIn("официант", overlay.custom_lexicon)
        self.assertIn("официант", overlay.loanword_roots)

    def test_guard_blocks_kazakhstan_false_peeling_stem(self):
        guard = RegressionGuard()
        ok, reason = guard.validate_candidate("қазақс")
        self.assertFalse(ok)
        self.assertIn("Reserved native root", reason)


if __name__ == "__main__":
    unittest.main()
