import unittest

import torch

from routing_schedule import BudgetedRouter
from routing_layers import returns


class BudgetedRouterTest(unittest.TestCase):
    def test_schedule_is_independent_of_prefix_and_only_observe_advances_it(self):
        router = BudgetedRouter((6, 10), threshold=None)
        experts = [lambda hidden: hidden] * 3
        prefix = (torch.zeros(1, 2), torch.tensor([[0.0, 8.0]]), torch.zeros(1, dtype=torch.long))
        transitions = []
        for step in range(1, 13):
            router.choose(prefix, experts[:router.expert_count])
            chosen = router.choose(prefix, experts[:router.expert_count])
            added = router.observe(prefix=None, chosen=chosen, experts=[])
            if added != chosen:
                transitions.append((step, added))
        self.assertEqual(transitions, [(6, 1), (10, 2)])
        self.assertEqual(router.birth_reasons, ["schedule", "schedule"])

    def test_quality_may_advance_birth_but_deadline_fills_any_remaining_slot(self):
        router = BudgetedRouter((6, 10), threshold=2.0)
        experts = [lambda hidden: hidden] * 3
        tokens = torch.zeros(1, dtype=torch.long)
        hard = (torch.zeros(1, 2), torch.tensor([[0.0, 8.0]]), tokens)
        easy = (torch.zeros(1, 2), torch.tensor([[8.0, 0.0]]), tokens)
        transitions = []
        for step in range(1, 13):
            added = router.observe(hard if step <= 4 else easy, 0, experts[:router.expert_count])
            if added:
                transitions.append((step, added))
        self.assertEqual(transitions, [(4, 1), (10, 2)])
        self.assertEqual(router.birth_reasons, ["prefix_nll", "deadline"])

    def test_returns_locates_repeated_domains_from_labels(self):
        phases = []
        for domain, expert in [("code", 0), ("pubmed", 1), ("german", 1), ("code", 0), ("german", 1)]:
            phases.append({"domain": domain, "updated": {expert: 64}, "routes_before_update": {expert: 64},
                           "held_out": {name: {"nll": 1.0} for name in ("code", "german", "pubmed")}})
        measured = returns({"phases": phases})
        self.assertEqual(set(measured), {"code", "german"})
        self.assertEqual(measured["code"]["return_route_windows"], 64)
        self.assertEqual(measured["german"]["return_route_windows"], 64)
