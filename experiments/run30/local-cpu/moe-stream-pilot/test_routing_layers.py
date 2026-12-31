import unittest
import torch
from torch.nn import functional as F


class QualityRouterTest(unittest.TestCase):
    def test_selects_lowest_prefix_nll(self):
        from routing_layers import QualityRouter

        router = QualityRouter("fixed", threshold=1.0)
        prefix = torch.ones(1, 1), torch.zeros(1, 2), torch.tensor([1])
        experts = [lambda _: torch.tensor([[4.0, 0.0]]),
                   lambda _: torch.tensor([[0.0, 4.0]]),
                   lambda _: torch.tensor([[0.0, 0.0]])]
        self.assertEqual(router.choose(prefix, experts), 1)

    def test_grows_after_four_hard_prefixes_and_caps_capacity(self):
        from routing_layers import QualityRouter

        router = QualityRouter("growing", threshold=1.0)
        hard = torch.ones(1, 1), torch.tensor([[4.0, 0.0]]), torch.tensor([1])
        easy = torch.ones(1, 1), torch.tensor([[4.0, 0.0]]), torch.tensor([0])
        experts = [lambda _: torch.zeros(1, 2)]
        self.assertLess(F.cross_entropy(easy[1], easy[2]).item(), 1.0)
        for prefix in (hard, hard, easy, hard, hard, hard):
            self.assertEqual(router.observe(prefix, 0, experts), 0)
        self.assertEqual(router.observe(hard, 0, experts), 1)
        for _ in range(4):
            chosen = router.observe(hard, 0, experts)
        self.assertEqual(chosen, 2)
        for _ in range(5):
            self.assertEqual(router.observe(hard, 0, experts), 0)
        self.assertEqual(router.expert_count, 3)


if __name__ == "__main__":
    unittest.main()