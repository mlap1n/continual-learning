import tempfile
import unittest
from pathlib import Path

from feedback_limits import check_start, remaining_forecast, pinned_deadline


class FeedbackLimitTests(unittest.TestCase):
    def test_deadline_cannot_extend_the_original_twelve_hours(self):
        p = {"start_epoch": 1000, "deadline_epoch": 44200}
        self.assertEqual(pinned_deadline(p, 55000), 44200)
        self.assertEqual(pinned_deadline(p, 44000), 44000)
        with self.assertRaises(ValueError):
            pinned_deadline(dict(p, deadline_epoch=70000), 70000)

    def test_expired_budget_is_rejected_before_start(self):
        with self.assertRaises(RuntimeError):
            pinned_deadline({"start_epoch": 1000, "deadline_epoch": 44200}, 44200, now=44200)

    def test_hot_start_refuses_before_launch(self):
        with self.assertRaises(RuntimeError):
            check_start([{"temp": 80}])
        check_start([{"temp": 77}, {"temp": 74}])

    def test_resume_budget_accounts_for_verified_case_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            forecast = {"with_margin": 12600, "export_s": 50}
            self.assertEqual(remaining_forecast(out, forecast), 12600)
            final = out / "original-s0-real" / "final"
            final.mkdir(parents=True)
            (final.parent / "result.json").touch()
            self.assertEqual(remaining_forecast(out, forecast), 12600)
            (final / "model.safetensors").touch()
            self.assertEqual(remaining_forecast(out, forecast), 11650)


if __name__ == "__main__":
    unittest.main()
