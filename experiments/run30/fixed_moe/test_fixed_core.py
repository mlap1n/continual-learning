import unittest

import torch

from fixed_core import Centroids, allocate, text_plan, owners_for, LoRAHead


class FixedMoETests(unittest.TestCase):
    def test_domain_owners_follow_run30_mixed_window_order(self):
        labels = owners_for({"german": .75, "dutch": .25}, 640)
        self.assertEqual(labels.tolist(), [1]*480+[2]*160)

    def test_holdout_and_text_budget_are_shared_for_mixed_day(self):
        ready, batches = text_plan(640, 32, 16, 3, 0, 15)
        self.assertEqual(len(batches), 114)
        self.assertEqual(len(ready), 608)
        self.assertEqual(torch.cat(batches).bincount(minlength=640).unique().tolist(), [0,3])

    def test_allocation_preserves_totals_without_spending_on_absent_domain(self):
        self.assertEqual(allocate(7, [1, 0, 1, 1]), [3,0,2,2])
        self.assertEqual(sum(allocate(2048, [450, 158])), 2048)

    def test_router_only_uses_seen_centroids_and_normalizes_prefix_features(self):
        router = Centroids(3, 2)
        router.observe(torch.tensor([[0., 4.], [2., 0.]]), torch.tensor([2,0]))
        self.assertEqual(router.choose(torch.tensor([[0., -1.], [0., 2.]])).tolist(), [0,2])
        self.assertEqual(router.count.tolist(), [1,0,1])

    def test_update_changes_only_selected_expert_and_snapshot_remains_independent(self):
        base = torch.nn.Linear(8, 40, bias=False).requires_grad_(False)
        model = LoRAHead(base, [4]*5)
        h = torch.randn(4, 8)
        teacher = model.snapshot(2)
        p0 = model(h, 0).detach().clone()
        p2 = model(h, 2).detach().clone()
        torch.testing.assert_close(p0, p2)
        opt = torch.optim.Adam(model.adapters.parameters())
        model(h, 2).square().sum().backward()
        opt.step()
        torch.testing.assert_close(model(h, 0), p0)
        torch.testing.assert_close(base(h) + teacher(h), p2)
        self.assertFalse(torch.equal(model(h, 2), p2))
        self.assertEqual(model.trainable_count, LoRAHead(base, [20]).trainable_count)


if __name__ == "__main__":
    unittest.main()
