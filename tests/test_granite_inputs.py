"""Check the Granite release inputs without a GPU or third-party packages."""

import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPLITS = json.loads((ROOT / "experiments/granite/windows.json").read_text())["windows"]


class GraniteInputTests(unittest.TestCase):
    def test_sizes_and_document_separation(self):
        sizes = {
            "nl_cal": 64, "de_cal": 64,
            "nl_train": 608, "de_train": 608, "de_next": 608,
            "de_reverse_train": 608, "nl_reverse_train": 608, "nl_reverse_next": 608,
            "nl": 512, "de": 512, "wiki": 512, "c4": 512,
        }
        self.assertEqual({name: len(rows) for name, rows in SPLITS.items()}, sizes)
        seen = {}
        for name, rows in SPLITS.items():
            source = name.split("_")[0]
            self.assertEqual(len(set(map(tuple, rows))), len(rows), name)
            for doc, offset in rows:
                self.assertGreaterEqual(offset, 0)
                self.assertEqual(seen.setdefault((source, doc), name), name)

    def test_public_sources(self):
        for name, pairs in SPLITS.items():
            if name not in ("wiki", "c4"):
                self.assertIn(name.split("_")[0], ("nl", "de"))
                self.assertTrue(all(isinstance(doc, int) and doc > 0 for doc, _ in pairs))
