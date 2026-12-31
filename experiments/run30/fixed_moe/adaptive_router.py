"""Online domain supervision, loss-based routing and traffic-weighted dream budgets."""

import torch
from torch import nn
from torch.nn import functional as F

from fixed_core import Centroids, allocate

RANK = 16
TEMPERATURE = 0.03
RIDGE = 0.0001
TRAFFIC_UPDATE = 0.25
REPLAY_PER_DOMAIN = 32
NEW_WINDOWS_PER_DOMAIN = 16


def features_with_bias(features):
    features = features.double()
    return torch.cat((features, features.new_ones((len(features), 1))), dim=1)


def fit_expected_nll(features, losses, penalty):
    # Per-window regret removes difficulty without changing the best expert.
    x = features_with_bias(features)
    y = (losses - losses.min(dim=1, keepdim=True).values).to(x)
    ridge = torch.eye(x.shape[1], dtype=x.dtype, device=x.device) * penalty
    ridge[-1, -1] = 0
    return torch.linalg.solve(x.T @ x / len(x) + ridge, x.T @ y / len(x))


def routing_weights(expected, k, temperature):
    ranking = expected.argsort(dim=1, stable=True)[:, :k]
    log_weights = (-expected.gather(1, ranking) / temperature).log_softmax(1)
    return ranking, log_weights


def mixture_logp(logp, ranking, log_weights):
    selected = logp.gather(1, ranking[:, :, None].expand(-1, -1, logp.shape[-1]))
    return (selected + log_weights[:, :, None]).logsumexp(1)


class AdaptiveRouter(nn.Module):
    def __init__(self, experts, width, window, traffic_top_k=2, *, admit_base=False):
        super().__init__()
        self.domain = Centroids(experts, width)
        self.traffic_top_k = traffic_top_k
        self.register_buffer("regression", torch.zeros(width + 1, experts + int(admit_base), dtype=torch.float64))
        self.register_buffer("ready", torch.zeros((), dtype=torch.bool))
        self.register_buffer("traffic", torch.full((experts,), 1 / experts, dtype=torch.float64))
        self.register_buffer("replay", torch.zeros(experts, REPLAY_PER_DOMAIN, window, dtype=torch.int32))
        self.register_buffer("replay_size", torch.zeros(experts, dtype=torch.long))

    def expected(self, features):
        return features_with_bias(F.normalize(features, dim=-1)) @ self.regression

    def choose(self, features, k):
        return routing_weights(self.expected(features), k, TEMPERATURE)

    def quota(self, total, batch_minimum, *, uniform=False, half_uniform=False):
        experts = len(self.traffic)
        # Scale the shares so the existing largest-remainder allocator uses exact integers.
        weights = [1] * experts if uniform else (self.traffic * 1_000_000_000).round().long().tolist()
        if half_uniform:
            if uniform:
                raise ValueError("Choose either uniform or half-uniform allocation")
            equal_budget = total // 2
            if equal_budget < batch_minimum * experts:
                raise ValueError(f"{equal_budget} equal slots cannot cover {experts} experts at {batch_minimum} each")
            counts = allocate(equal_budget, [1] * experts)
            # Break traffic ties in favor of experts with fewer uniform slots.
            order = sorted(range(experts), key=counts.__getitem__)
            traffic = allocate(total - equal_budget, [weights[owner] for owner in order])
            for owner, count in zip(order, traffic):
                counts[owner] += count
            return counts
        minimum = max(batch_minimum, total // (5 * experts))
        remaining = total - minimum * experts
        if remaining < 0:
            raise ValueError(f"{total} slots cannot cover {experts} experts at {minimum} each")
        return [minimum + count for count in allocate(remaining, weights)]

    @torch.no_grad()
    def observe_traffic(self, features):
        if not bool(self.ready):
            return torch.full_like(self.traffic, 1 / len(self.traffic))
        # Base dreams have a fixed quota, so the traffic half is ranked among the domain experts.
        domain_costs = self.expected(features)[:, :len(self.traffic)]
        ranking, log_weights = routing_weights(domain_costs, self.traffic_top_k, TEMPERATURE)
        share = torch.zeros_like(self.traffic)
        share.scatter_add_(0, ranking.flatten(), log_weights.exp().flatten())
        share /= len(features)
        self.traffic.lerp_(share, TRAFFIC_UPDATE)
        return share

    @torch.no_grad()
    def observe_real(self, rows, features, owners):
        correct_before = int((self.domain.choose(features) == owners).sum())
        share = self.observe_traffic(features)
        self.domain.observe(features, owners)
        for owner in owners.unique().tolist():
            seen = self.replay[owner, :self.replay_size[owner]]
            new = rows[owners == owner][:NEW_WINDOWS_PER_DOMAIN].to(self.replay)
            kept = torch.cat((seen, new))[-REPLAY_PER_DOMAIN:]
            self.replay[owner, :len(kept)].copy_(kept)
            self.replay_size[owner] = len(kept)
        return correct_before, share

    def replay_windows(self):
        return torch.cat([self.replay[i, :size] for i, size in enumerate(self.replay_size.tolist())])

    @torch.no_grad()
    def fit(self, features, losses):
        normalized = F.normalize(features, dim=-1)
        self.regression.copy_(fit_expected_nll(normalized, losses, RIDGE))
        self.ready.fill_(True)
