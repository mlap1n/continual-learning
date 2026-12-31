import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from swift_training.__main__ import parser
from swift_training.launch import build_continual_plan


class ContinualLaunchTests(unittest.TestCase):
    def setUp(self):
        self.scratch = TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        root = Path(self.scratch.name)
        self.model = root / "model"
        self.model.mkdir()
        (self.model / "config.json").write_text(json.dumps({
            "model_type": "gpt2", "n_positions": 32, "vocab_size": 64,
        }))
        self.train = root / "data"
        self.train.mkdir()
        (self.train / "manifest.json").write_text("{}")
        self.protocol = root / "protocol.json"
        self.protocol.write_text(json.dumps({
            "id": "tiny", "phases": [[3, {"code": 8}]], "day_windows": 8,
            "window_tokens": 9, "vocab_size": 64,
            "settings": {"batch_size": 2, "held_out_windows": 2},
            "dream": {"prediction_tokens": 8, "burn_tokens": 2, "top_k": 32},
            "arms": ["day_whole_morning_evening_once"],
        }))

    def make_plan(self, **overrides):
        settings = {
            "model": self.model, "train": self.train, "protocol": self.protocol,
            "arm": "day_whole_morning_evening_once", "seed": 7,
            "cards": (), "days": 3, "stop_after_day": 1, "micro_batch": 1,
        }
        return build_continual_plan(**(settings | overrides))

    def test_dispatches_native_runner_with_read_only_inputs(self):
        plan = self.make_plan()
        self.assertEqual(plan.swift[:4], ("python", "-B", "-m", "swift_training.continual_run"))
        self.assertTrue(plan.offline)
        self.assertEqual(plan.cards, ())
        self.assertTrue(all(m.readonly for m in plan.mounts))
        self.assertEqual({m.target for m in plan.mounts},
                         {"/inputs/model", "/inputs/train", "/inputs/protocol.json", "/workspace/swift_training"})

    def test_rejects_invalid_scope_and_parallel_selection(self):
        for edits in ({"cards": (0, 1)}, {"days": 4}, {"micro_batch": 3}, {"stop_after_day": 3}):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                self.make_plan(**edits)

    def test_rejects_missing_checkpoint_and_target_before_checkpoint(self):
        resume = self.train / "resume"
        resume.mkdir()
        with self.assertRaises(ValueError):
            self.make_plan(resume=resume)
        (resume / "checkpoint.json").write_text('{"completed_day":2}')
        (resume / "training_state.pt").touch()
        with self.assertRaises(ValueError):
            self.make_plan(resume=resume, days=1, stop_after_day=None)
        plan = self.make_plan(resume=resume, stop_after_day=None)
        self.assertIn("/inputs/resume", plan.swift)
        self.assertEqual(plan.mounts[-1].target, "/inputs/resume")

    def test_cli_keeps_existing_gpu_defaults_and_accepts_continual_arguments(self):
        args = parser().parse_args([
            "plan", "gpt2-continual", "--model", str(self.model), "--train", str(self.train),
            "--protocol", str(self.protocol), "--cpu", "--days", "2",
        ])
        self.assertTrue(args.cpu)
        self.assertEqual(args.days, 2)

    def test_can_recover_export_from_final_day_checkpoint(self):
        resume = self.train / "final-day"
        resume.mkdir()
        (resume / "checkpoint.json").write_text('{"completed_day":2}')
        (resume / "training_state.pt").touch()
        plan = self.make_plan(resume=resume, days=2, stop_after_day=None)
        self.assertIn("/inputs/resume", plan.swift)

    def test_rejects_arm_outside_the_implemented_schedule(self):
        settings = json.loads(self.protocol.read_text())
        settings["arms"] = ["unknown-arm"]
        self.protocol.write_text(json.dumps(settings))
        with self.assertRaisesRegex(ValueError, "choose an arm"):
            self.make_plan(arm="unknown-arm")
