import unittest

import torch

from replay_pilot import check_generated, proposal, replay_sources


class ReplayPilotTest(unittest.TestCase):
    def test_source_schedule_has_equal_budget_and_only_past_examples(self):
        first = replay_sources(320, seed=0)
        self.assertEqual(first, replay_sources(320, seed=0))
        self.assertNotEqual(first, replay_sources(320, seed=1))
        self.assertEqual(list(first), list(range(8, 321, 8)))
        self.assertTrue(all(0 <= source < step - 1 for step, source in first.items()))

    def test_paired_replay_uses_its_source_and_control_repeats_current(self):
        real = [10, 11, 12]
        synthetic = {0: 99}
        self.assertEqual(proposal("repeat-current", real, synthetic, 2, 0), 12)
        self.assertEqual(proposal("real-replay", real, synthetic, 2, 0), 10)
        self.assertEqual(proposal("synthetic-replay", real, synthetic, 2, 0), 99)

    def test_generated_windows_keep_prefix_and_reject_heldout_overlap(self):
        window = torch.arange(65).unsqueeze(0)
        output = window + 200
        output[:, :16] = window[:, :16]
        check_generated(window[:, :16], output, torch.arange(65, 130).unsqueeze(0))
        with self.assertRaisesRegex(ValueError, "overlap"):
            check_generated(window[:, :16], output, output)
        output[0, 0] = 4
        with self.assertRaisesRegex(ValueError, "prefix"):
            check_generated(window[:, :16], output, torch.arange(65, 130).unsqueeze(0))
