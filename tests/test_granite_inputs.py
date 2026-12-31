"""Check the Granite release inputs without a GPU or third-party packages."""

import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "experiments/granite/windows.json").read_text())
SPLITS = MANIFEST["windows"]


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
        self.assertEqual(len(MANIFEST["experts"]), 12)
        self.assertTrue(all(0 <= i < 32 for i in MANIFEST["experts"]))
        self.assertRegex(MANIFEST["sha256"], r"^[a-f0-9]{64}$")
        self.assertEqual(set(MANIFEST["dump"]), {"nl", "de"})
        for language, spec in MANIFEST["dump"].items():
            self.assertRegex(spec["url"], r"^https://huggingface[.]co/datasets/wikimedia/wikipedia/resolve/[a-f0-9]{40}/20231101[.]" + language + "/train-")
            self.assertRegex(spec["sha256"], r"^[a-f0-9]{64}$")
        used = set()
        for name, pairs in SPLITS.items():
            if name not in ("wiki", "c4"):
                self.assertIn(name.split("_")[0], ("nl", "de"))
                for doc, offset in pairs:
                    self.assertGreater(doc, 0)
                    self.assertIn(offset, range(4))
                    key = (name.split("_")[0], doc)
                    self.assertNotIn(key, used)
                    used.add(key)
        self.assertEqual(len(used), 4800)
