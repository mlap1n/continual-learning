"""Always-on output adapter and its causal mixture distillation path."""
import torch
from torch import nn

from fixed_core import DOMAINS, PREFIX

SHARED = len(DOMAINS)
ROUTED_K = 2


class DomainSnapshot(nn.Module):
    def __init__(self, domain, shared):
        super().__init__()
        self.domain = domain
        self.shared = shared

    def forward(self, hidden):
        return self.domain(hidden) + self.shared(hidden)


def domain_snapshot(head, owner):
    return DomainSnapshot(head.snapshot(owner), head.snapshot(SHARED)).eval()


def common_logits(head, hidden):
    return head.base(hidden) + head.adapters[SHARED](hidden)


def domain_logits(head, hidden, owner):
    with torch.no_grad():
        common = common_logits(head, hidden)
    return common + head.adapters[owner](hidden)


def base_dream_logp(head, router, hidden):
    """Distill the deployed mixture while gradients flow to the shared adapter."""
    with torch.no_grad():
        ranks, weights = router.choose(hidden[:, :PREFIX].mean(1).cpu(), ROUTED_K)
    common = common_logits(head, hidden)
    suffix_start = PREFIX - 1
    rows = []
    for i, (owners, log_weights) in enumerate(zip(ranks.tolist(), weights)):
        context = hidden[i, suffix_start:]
        logits = common[i, suffix_start:]
        with torch.no_grad():
            corrections = [head.adapters[owner](context) for owner in owners]
        left, right = [
            (logits + delta).log_softmax(-1) + weight
            for delta, weight in zip(corrections, log_weights.to(logits))
        ]
        prefix = common[i, :suffix_start].log_softmax(-1)
        rows.append(torch.cat((prefix, torch.logaddexp(left, right)), dim=0))
    return torch.stack(rows)
