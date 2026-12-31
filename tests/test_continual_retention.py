"""Verify the retention boundary with ordinary files and directories."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from swift_training.continual_retention import prune_published_checkpoints


class ContinualRetentionTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.parent = self.root / "checkpoints"
        self.parent.mkdir()
        self.identity = {"arm": "test", "seed": 1}

    def checkpoint(self, day, identity=None):
        folder = self.parent / f"day-{day:04d}"
        folder.mkdir()
        (folder / "checkpoint.json").write_text(json.dumps({
            "version": 1, "completed_day": day, "identity": identity or self.identity,
        }))
        (folder / "training_state.pt").write_bytes(b"published")
        return folder

    def test_keeps_the_latest_two_completed_days_in_numeric_order(self):
        for day in (9998, 9999, 10000):
            self.checkpoint(day)
        prune_published_checkpoints(self.parent, self.identity)
        self.assertEqual({p.name for p in self.parent.iterdir()}, {"day-9999", "day-10000"})

    def test_preserves_export_partial_checkpoints_and_unrelated_objects(self):
        for day in (1, 2, 3):
            self.checkpoint(day)
        different_run = self.checkpoint(4, {"arm": "other"})
        annotated = self.checkpoint(5)
        (annotated / "notes.txt").write_text("keep me")
        incomplete = self.checkpoint(6)
        (incomplete / "training_state.pt").unlink()
        staged = self.parent / ".day-0007-work"
        staged.mkdir()
        (staged / "checkpoint.json").write_text("{}")
        link = self.parent / "day-0008"
        link.symlink_to(different_run, target_is_directory=True)
        export = self.root / "export"
        export.mkdir()
        weights = export / "model.safetensors"
        weights.write_bytes(b"export")
        prune_published_checkpoints(self.parent, self.identity)
        self.assertFalse((self.parent / "day-0001").exists())
        self.assertTrue((self.parent / "day-0002").exists())
        self.assertTrue((self.parent / "day-0003").exists())
        self.assertTrue(all(path.exists() for path in (different_run, annotated, incomplete, staged, link)))
        self.assertEqual(weights.read_bytes(), b"export")

    def test_one_completed_day_remains_available(self):
        last = self.checkpoint(1)
        prune_published_checkpoints(self.parent, self.identity)
        self.assertTrue(last.exists())
