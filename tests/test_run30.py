from argparse import Namespace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from swift_training.run30 import CASES, CODE, MANIFEST, RUNTIME, read, train, training_plan


class Run30PlanTests(unittest.TestCase):
    def make_args(self, case, **options):
        defaults = dict(case=case, out=Path("/tmp/job"), models=Path("/tmp/models"),
                        reference=Path("/tmp/reference"), benchmark=Path("/tmp/benchmark"),
                        parent=None, probe=False, gpus=None, image="training:test", target_day=None)
        return Namespace(**(defaults | options))

    def test_all_profiles_have_their_original_worker_and_read_only_inputs(self):
        for case in CASES:
            with self.subTest(case=case):
                parent = Path("/tmp/parent") if case in ("medium-clean", "medium-noisy") else None
                command, _, sources, _, _, work = training_plan(self.make_args(case, parent=parent))
                entry = "train.py" if work == "/app" else "production.py" if case == "xl-nodream" else "worker.py"
                self.assertIn(entry, sources)
                self.assertEqual(sources[RUNTIME.name], RUNTIME.read_bytes())
                self.assertTrue(any("dst=/reference,readonly" in arg for arg in command))
                self.assertTrue(any("dst=/model,readonly" in arg for arg in command))
                if case.startswith("xl-"):
                    self.assertTrue(any("dst=/audit/windows.pt,readonly" in arg for arg in command))
                if case in ("medium-free", "medium-nodream"):
                    self.assertEqual(len(json.loads(sources["verified-baseline.json"])), 8)
                if parent:
                    self.assertIn("chat_noise.py", sources)
                    self.assertIn("daily_checkpoint.py", sources)

    def test_xl_nodream_records_the_published_learning_rate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "models/gpt2-xl"
            model.mkdir(parents=True)
            (model / "model.safetensors").touch()
            args = self.make_args("xl-nodream", models=root / "models", out=root / "run",
                                  hours=None, plan=False, resume=False)
            with (
                patch("swift_training.run30.benchmark_path"),
                patch("swift_training.run30.subprocess.check_output", return_value="test-image"),
                patch("swift_training.run30.pin_gpu_order", side_effect=lambda cmd, cards: cmd),
                patch("swift_training.run30.launch", return_value=0),
                patch("builtins.print"),
            ):
                self.assertEqual(train(args), 0)
            protocol = read(args.out / "protocol.json")
            self.assertEqual(protocol["learning_rate"], 3e-6)
            self.assertEqual(protocol["days"], 38)
            self.assertEqual(protocol["seed"], 0)

    def test_rejects_wrong_gpu_count_and_missing_parent(self):
        for args in (self.make_args("xl-nodream", gpus=(0, 1, 2, 3)),
                     self.make_args("medium-noisy"),
                     self.make_args("xl-shared-ffn", gpus=(0, 0, 1, 2))):
            with self.subTest(case=args.case), self.assertRaises(ValueError):
                training_plan(args)

    def test_benchmark_manifest_covers_all_fresh_windows(self):
        manifest = read(MANIFEST)
        self.assertEqual(len(manifest["fresh"]), 8)
        self.assertEqual(sum(row["windows"] for row in manifest["fresh"].values()), 4203)
        self.assertEqual(manifest["targets"], 256)

    def test_source_pins(self):
        from swift_training.run30_data import stream_files
        files = list(stream_files(Path("data")))
        self.assertEqual(len(files), 7)
        for path, url, digest in files:
            self.assertTrue(url.startswith("https://huggingface.co/datasets/"))
            self.assertRegex(digest, r"^[0-9a-f]{64}$")
        self.assertEqual(len(read(CODE / "settings.json")["A"]["schedule_of"]), 39)

    def test_verification_day(self):
        for case in ("medium-free", "medium-nodream"):
            training_plan(self.make_args(case, target_day=1))
            with self.assertRaises(ValueError):
                training_plan(self.make_args(case, target_day=75))
        with self.assertRaises(ValueError):
            training_plan(self.make_args("xl-nodream", target_day=1))


if __name__ == "__main__":
    unittest.main()
