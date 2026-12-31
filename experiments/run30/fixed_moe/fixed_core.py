"""Shared planning and routing for the fixed-domain finetune_free arms."""

import copy

import torch
from torch import nn
from torch.nn import functional as F

DOMAINS = ("code", "german", "dutch", "pubmed", "french")
PREFIX = 16


def owners_for(spec, size):
    if isinstance(spec, str):
        spec = {spec: 1.0}
    owners = [DOMAINS.index(domain) for domain, share in spec.items() for _ in range(round(share*size))]
    if len(owners) != size:
        raise ValueError(f"Domain shares produce {len(owners)} owners for {size} windows")
    return torch.tensor(owners, dtype=torch.long)


def allocate(total, counts):
    """Integer allocation with the largest remainders and deterministic ties."""
    size = sum(counts)
    if size <= 0:
        raise ValueError("No active experts")
    result = [total*n//size for n in counts]
    order = sorted(range(len(counts)), key=lambda i: (-(total*counts[i] % size), i))
    for i in order[:total-sum(result)]:
        result[i] += 1
    return result


def text_plan(size, holdout, batch, passes, seed, day):
    generator = torch.Generator().manual_seed(1_000_003*(seed+1)+7_919*day)
    train = torch.randperm(size, generator=generator)[holdout:]
    if not len(train) or len(train) % batch:
        raise ValueError("Trainable row count must be divisible by the global batch")
    batches = []
    for _ in range(passes):
        shuffled = train[torch.randperm(len(train), generator=generator)]
        batches.extend(shuffled.split(batch))
    return train, batches


class Centroids(nn.Module):
    def __init__(self, count, width):
        super().__init__()
        self.register_buffer("sums", torch.zeros(count, width, dtype=torch.float64))
        self.register_buffer("count", torch.zeros(count, dtype=torch.long))

    @torch.no_grad()
    def observe(self, features, owners):
        features = F.normalize(features.to(self.sums), dim=-1)
        self.sums.index_add_(0, owners, features)
        self.count += torch.bincount(owners, minlength=len(self.count))

    @torch.no_grad()
    def choose(self, features):
        seen = self.count > 0
        if not bool(seen.any()):
            return torch.full((len(features),), -1, device=features.device, dtype=torch.long)
        scores = F.normalize(features.to(self.sums), dim=-1) @ F.normalize(self.sums, dim=-1).T
        return scores.masked_fill(~seen, -torch.inf).argmax(dim=-1)


class Adapter(nn.Module):
    def __init__(self, width, vocab, rank):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, vocab, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden):
        return self.up(self.down(hidden))


class LoRAHead(nn.Module):
    def __init__(self, base, ranks):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.adapters = nn.ModuleList(
            Adapter(base.in_features, base.out_features, rank).to(base.weight)
            for rank in ranks
        )

    @property
    def trainable_count(self):
        return sum(p.numel() for p in self.adapters.parameters())

    def forward(self, hidden, owner):
        logits = self.base(hidden)
        return logits if owner == -1 else logits + self.adapters[owner](hidden)

    def snapshot(self, owner):
        return copy.deepcopy(self.adapters[owner]).requires_grad_(False).eval()
