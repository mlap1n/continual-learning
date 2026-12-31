import unittest

import torch

from base_dreams import base_teacher_quota, distillation_targets, split_base_pool


class BaseDreamTests(unittest.TestCase):
    def test_base_uses_one_sixth_of_the_equal_half(self):
        traffic = [.4, .3, .2, .1, 0.]
        self.assertEqual(base_teacher_quota(2048, 16, traffic), [581, 478, 376, 272, 170, 171])
        self.assertEqual(base_teacher_quota(274, 1, traffic), [78, 64, 50, 37, 22, 23])
        with self.assertRaises(ValueError):
            base_teacher_quota(500, 16, traffic)

    def test_base_dreams_and_updates_go_to_balanced_adapter_partitions(self):
        rows = torch.arange(171)
        parts = split_base_pool((rows, rows + 1), 5)
        self.assertEqual([len(x[0]) for x in parts], [35, 34, 34, 34, 34])
        torch.testing.assert_close(torch.cat([x[0] for x in parts]), rows)
        self.assertTrue(all(torch.equal(tgt, src + 1) for src, tgt in parts))
        teachers = torch.tensor([0, 1, 2, 3, 4] + [5] * 23)
        targets = distillation_targets(teachers, 5)
        self.assertEqual(targets[:5].tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(targets[5:].bincount().tolist(), [5, 5, 5, 4, 4])
        dedicated = distillation_targets(teachers, 5, dedicated_base=True)
        self.assertEqual(dedicated.tolist(), teachers.tolist())



if __name__ == "__main__":
    unittest.main()
