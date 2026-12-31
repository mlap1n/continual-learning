import unittest

import torch

from adaptive_router import AdaptiveRouter, mixture_logp, routing_weights


class AdaptiveRouterTests(unittest.TestCase):
    def test_quota_conserves_budget_and_gives_every_expert_a_batch(self):
        router = AdaptiveRouter(5, 3, 5)
        self.assertEqual(router.quota(2048, 16), [410, 410, 410, 409, 409])
        router.observe_traffic(torch.zeros(20, 3))
        torch.testing.assert_close(router.traffic, torch.full((5,), .2, dtype=torch.float64))
        router.regression[-1].copy_(torch.tensor([0., .1, 1., 1., 1.]))
        router.ready.fill_(True)
        router.observe_traffic(torch.zeros(20, 3))
        quota = router.quota(2048, 16)
        self.assertEqual(sum(quota), 2048)
        self.assertTrue(all(x >= 16 for x in quota))
        self.assertGreater(quota[0], quota[1])
        self.assertGreater(quota[1], quota[2])
        self.assertLessEqual(max(quota[2:]) - min(quota[2:]), 1)
        self.assertEqual(quota[2:], sorted(quota[2:], reverse=True))

    def test_uniform_dream_quotas_ignore_recorded_traffic(self):
        router = AdaptiveRouter(5, 3, 5)
        router.traffic.copy_(torch.tensor([.6, .2, .1, .07, .03], dtype=torch.float64))
        self.assertNotEqual(router.quota(2048, 16), [410, 410, 410, 409, 409])
        self.assertEqual(router.quota(2048, 16, uniform=True), [410, 410, 410, 409, 409])
        self.assertEqual(router.quota(274, 1, uniform=True), [55, 55, 55, 55, 54])
        with self.assertRaises(ValueError):
            router.quota(79, 16, uniform=True)

    def test_half_uniform_quota_splits_both_budgets_and_balances_rounding(self):
        router = AdaptiveRouter(5, 3, 5)
        self.assertEqual(router.quota(2048, 16, half_uniform=True), [410, 410, 410, 409, 409])
        self.assertEqual(router.quota(274, 1, half_uniform=True), [55, 55, 55, 55, 54])
        router.traffic.copy_(torch.tensor([.4, .3, .2, .1, 0.], dtype=torch.float64))
        self.assertEqual(router.quota(2048, 16, half_uniform=True), [615, 512, 410, 307, 204])
        self.assertEqual(router.quota(274, 1, half_uniform=True), [83, 69, 54, 41, 27])
        with self.assertRaises(ValueError):
            router.quota(159, 16, half_uniform=True)

    def test_probability_mixture_uses_selected_expert_weights(self):
        expected = torch.tensor([[2., 0., 1.]])
        indices, log_weights = routing_weights(expected, 2, 1.)
        self.assertEqual(indices.tolist(), [[1, 2]])
        torch.testing.assert_close(log_weights.exp().sum(1), torch.ones(1))
        logp = torch.tensor([[[.1], [.8], [.3]]]).log()
        answer = (.8 * log_weights[0, 0].exp() + .3 * log_weights[0, 1].exp()).log()
        torch.testing.assert_close(mixture_logp(logp, indices, log_weights).squeeze(), answer)
        indices, log_weights = routing_weights(expected, 3, 1.)
        self.assertEqual(indices.tolist(), [[1, 2, 0]])
        torch.testing.assert_close(log_weights.exp().sum(1), torch.ones(1))

    def test_base_adapter_can_rank_first_without_receiving_domain_traffic_quota(self):
        router = AdaptiveRouter(5, 3, 5, admit_base=True)
        router.regression[-1].copy_(torch.tensor([1., 2., 3., 4., 5., 0.]))
        router.ready.fill_(True)
        features = torch.zeros(4, 3)
        ranking, _ = router.choose(features, 2)
        self.assertEqual(ranking.tolist(), [[5, 0]] * 4)
        share = router.observe_traffic(features)
        self.assertEqual(len(share), 5)
        self.assertGreater(float(share[0]), 0.999)
        self.assertEqual(float(share[2:].sum()), 0.)
        self.assertAlmostEqual(float(share.sum()), 1.)
        self.assertEqual(len(router.domain.count), 5)

    def test_router_supervision_and_traffic_survive_checkpoint_restore(self):
        router = AdaptiveRouter(5, 3, 5)
        rows = torch.arange(20).reshape(4, 5)
        features = torch.tensor([[1., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 1., 0.]])
        labels = torch.tensor([0, 0, 1, 1])
        before, _ = router.observe_real(rows, features, labels)
        self.assertEqual(before, 0)
        self.assertEqual(router.domain.choose(features).tolist(), labels.tolist())
        self.assertEqual(router.replay_windows().tolist(), rows.tolist())
        losses = torch.tensor([[1., 2., 3., 3., 3.], [1., 2., 3., 3., 3.],
                              [2., 1., 3., 3., 3.], [2., 1., 3., 3., 3.]])
        router.fit(features, losses)
        self.assertEqual(router.expected(features).argmin(1).tolist(), labels.tolist())
        router.observe_traffic(features)
        restored = AdaptiveRouter(5, 3, 5)
        restored.load_state_dict(router.state_dict())
        self.assertEqual(restored.quota(2048, 16), router.quota(2048, 16))
        torch.testing.assert_close(restored.replay_windows(), router.replay_windows())
        torch.testing.assert_close(restored.expected(features), router.expected(features))


if __name__ == "__main__":
    unittest.main()
