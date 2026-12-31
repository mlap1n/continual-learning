import unittest
from pathlib import Path
import importlib.util

import torch


class PilotTest(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).with_name("pilot.py")
        self.assertTrue(path.is_file(), "CPU pilot entry point is missing")
        spec = importlib.util.spec_from_file_location("pilot", path)
        self.pilot = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.pilot)

    def test_growth_requires_evidence_and_respects_cap(self):
        a, b, c = torch.eye(3)
        router = self.pilot.Router("growing", a.repeat(16, 1), 2, 0.2, 3)
        for index in (1, 2):
            self.assertEqual(router.choose(b), 0)
            self.assertEqual(router.observe(b, 0), 0, index)
        self.assertEqual(router.observe(b, 0), 1)
        self.assertEqual(router.choose(b), 1)
        for _ in range(5):
            router.observe(c, router.choose(c))
        self.assertEqual(len(router.centers), 2)

    def test_prediction_uses_only_prefix(self):
        self.assertEqual(self.pilot.PREFIX, 16)
        self.assertTrue(all(i >= self.pilot.PREFIX - 1 for i in self.pilot.PREDICTIONS))

    def test_same_zero_residual_at_initialization(self):
        torch.manual_seed(11)
        model = self.pilot.Expert(5, 13, 4)
        torch.testing.assert_close(model(torch.randn(8, 5)), torch.zeros(8, 13))


if __name__ == "__main__":
    unittest.main(verbosity=2)