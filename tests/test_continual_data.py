"""Verify the data boundary with synthetic, deterministic token windows."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from swift_training.continual_data import (
    audit_snapshot, domain_slices, load_verified_snapshot, make_windows, validate_held_out,
)


class ContinualDataTests(unittest.TestCase):
    def test_mixed_days_consume_nonoverlapping_domain_slices(self):
        phases = [(1, {"code": 4}), (2, {"code": 2, "de": 2})]
        self.assertEqual(list(domain_slices(phases, day_windows=4)), [
            {"code": (0, 4)}, {"code": (4, 6), "de": (0, 2)},
            {"code": (6, 8), "de": (2, 4)},
        ])

    def test_windows_record_document_bounds_and_drop_only_the_final_tail(self):
        docs = [(0, [1, 2]), (1, [3, 4, 5, 6, 7])]
        windows = list(make_windows(docs, width=4, eos_token_id=9))
        self.assertEqual(windows, [
            {"input_ids": [1, 2, 9, 3], "documents": [0, 1]},
            {"input_ids": [4, 5, 6, 7], "documents": [1]},
        ])

    def test_held_out_overlap_at_unaligned_offset_is_detected(self):
        held = [(6, 7, 8, 9)]
        overlaps = validate_held_out(held, span=3)
        self.assertTrue(overlaps((42, 6, 7, 8)))
        self.assertFalse(overlaps((6, 8, 7, 9)))

    def test_manifest_fingerprint_tracks_domain_order_on_mixed_days(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            protocol = {
                "id": "test-order", "window_tokens": 4, "vocab_size": 10,
                "held_out_span": 3, "day_windows": 2,
                "phases": [[1, {"code": 1, "german": 1}]],
                "sources": {"code": {"validation_windows": 1}, "german": {"validation_windows": 1}},
            }
            for key, tokens, doc in (
                ("code", [1, 2, 3, 4], 1), ("german", [4, 3, 2, 1], 1),
                ("code_val", [5, 6, 7, 8], 0), ("german_val", [8, 7, 6, 5], 0),
            ):
                (root / f"{key}.jsonl").write_text(
                    json.dumps({"input_ids": tokens, "documents": [doc]}) + chr(10), encoding="utf-8"
                )
            original = audit_snapshot(root, protocol)
            protocol["phases"] = [[1, {"german": 1, "code": 1}]]
            self.assertNotEqual(original["protocol_sha256"], audit_snapshot(root, protocol)["protocol_sha256"])

    def test_snapshot_hash_checks_leakage_and_token_counts(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            rows = {
                "code": [{"input_ids": [1, 2, 3, 4], "documents": [1]}],
                "code_val": [{"input_ids": [8, 4, 6, 4], "documents": [0]}],
            }
            protocol = {
                "id": "test-v1", "window_tokens": 4, "vocab_size": 10,
                "held_out_span": 3, "day_windows": 1,
                "phases": [[1, {"code": 1}]], "sources": {
                    "code": {"validation_windows": 1, "repo": "test/code", "split": "train"},
                },
            }

            def write_rows():
                for key, value in rows.items():
                    (root / f"{key}.jsonl").write_text(
                        "".join(json.dumps(row) + "\n" for row in value), encoding="utf-8"
                    )

            write_rows()
            original = audit_snapshot(root, protocol)
            self.assertEqual(original["windows"]["code"]["rows"], 1)
            self.assertEqual(original, audit_snapshot(root, protocol))
            rows["code"][0]["input_ids"] = [5, 8, 4, 6]
            write_rows()
            with self.assertRaisesRegex(ValueError, "held-out"):
                audit_snapshot(root, protocol)
            rows["code"][0]["input_ids"] = [5, 2, 3, 4]
            write_rows()
            self.assertNotEqual(original, audit_snapshot(root, protocol))
            rows["code"][0]["documents"] = [0]
            write_rows()
            with self.assertRaisesRegex(ValueError, "document"):
                audit_snapshot(root, protocol)


class VerifiedSnapshotTests(unittest.TestCase):
    def test_tampered_window_is_rejected_before_training(self):
        protocol = {
            "id": "tiny", "day_windows": 1, "window_tokens": 4, "vocab_size": 32,
            "held_out_span": 2, "phases": [[1, {"code": 1}]],
            "sources": {"code": {"validation_windows": 1}},
        }
        with TemporaryDirectory() as temp:
            root = Path(temp)
            train = root / "code.jsonl"
            train.write_text(json.dumps({"input_ids": [1, 2, 3, 4], "documents": [1]}) + chr(10))
            (root / "code_val.jsonl").write_text(
                json.dumps({"input_ids": [5, 6, 7, 8], "documents": [0]}) + chr(10)
            )
            manifest = audit_snapshot(root, protocol)
            (root / "manifest.json").write_text(json.dumps(manifest))
            snapshot, training, held = load_verified_snapshot(root, protocol)
            self.assertEqual(snapshot, manifest)
            self.assertEqual(training["code"], [[1, 2, 3, 4]])
            self.assertEqual(held["code_val"], [[5, 6, 7, 8]])
            train.write_text(train.read_text().replace("1, 2", "9, 2"))
            with self.assertRaisesRegex(ValueError, "digest"):
                load_verified_snapshot(root, protocol)
