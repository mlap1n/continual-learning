"""Frozen GPT-2 projections with context-local Shared and domain adapters."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import copy

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from fixed_core import Adapter, DOMAINS, PREFIX

SHARED = len(DOMAINS)
ROUTED_K = 2
_ACTIVE = ContextVar("active_block_adapters", default=())


@contextmanager
def activate(route):
    key = _ACTIVE.set(route)
    try:
        yield
    finally:
        _ACTIVE.reset(key)


class RoutedProjection(nn.Module):
    def __init__(self, base, index):
        super().__init__()
        self.base = base
        self.index = index

    def forward(self, hidden):
        result = self.base(hidden)
        for group, learn in _ACTIVE.get():
            adapter = group[self.index]
            down = adapter.down.weight
            up = adapter.up.weight
            if not learn:
                down, up = down.detach(), up.detach()
            result = result + F.linear(F.linear(hidden, down), up)
        return result


def checkpointed_forward(forward):
    @wraps(forward)
    def decorated(*args, **kwargs):
        route = _ACTIVE.get()
        if not torch.is_grad_enabled() or not any(learn for _, learn in route):
            return forward(*args, **kwargs)

        def recompute(*inputs):
            with activate(route):
                return forward(*inputs, **kwargs)

        return checkpoint(recompute, *args, use_reentrant=False, preserve_rng_state=False)
    return decorated


def patch(model, *, rematerialize=False):
    sizes = []

    def attach(parent, name, dims):
        original = getattr(parent, name)
        index = len(sizes)
        sizes.append(dims)
        setattr(parent, name, RoutedProjection(original, index))

    for block in model.transformer.h:
        for unit, names in ((block.attn, ("c_attn","c_proj")), (block.mlp, ("c_fc","c_proj"))):
            for name in names:
                weight = getattr(unit,name).weight
                attach(unit, name, tuple(weight.shape))
        if rematerialize:
            block.forward = checkpointed_forward(block.forward)
    head = model.lm_head
    attach(model, "lm_head", (head.in_features, head.out_features))
    return sizes


class Bank(nn.Module):
    def __init__(self, sizes, ranks, device):
        super().__init__()
        self.adapters = nn.ModuleList(
            nn.ModuleList(Adapter(width, vocab, rank) for width, vocab in sizes)
            for rank in ranks
        ).to(device)

    @property
    def trainable_count(self):
        return sum(p.numel() for p in self.parameters())

    def snapshots(self):
        return copy.deepcopy(self.adapters).cpu().eval().requires_grad_(False)


def logits(model, ids, route=(), *, past=None, cache=False, last=False):
    with activate(route):
        hidden = model.transformer(input_ids=ids, past_key_values=past, use_cache=cache or past is not None)
        value = hidden.last_hidden_state[:, -1:] if last else hidden.last_hidden_state
        return model.lm_head(value), hidden.past_key_values


@torch.no_grad()
def features(model, rows):
    items = []
    for tokens in rows[:, :PREFIX].split(16):
        with activate(()):
            args=tokens.to(model.device,dtype=torch.long)
            state=model.transformer(input_ids=args,use_cache=False).last_hidden_state
            items.append(state.mean(1).cpu())
    return torch.cat(items)


def branch(shared, domain, *, learn_shared=False, learn_domain=False):
    return ((shared, learn_shared), (domain, learn_domain))


class Teacher:
    def __init__(self, model, snapshot):
        self.model = model
        self.route = () if snapshot is None else tuple(
            (each.to(model.device),False) for each in snapshot
        )

    @torch.no_grad()
    def logits(self, ids, past=None, cache=False, last=False):
        return logits(self.model, ids, self.route, past=past, cache=cache, last=last)


def base_dream_logp(model, adapters, router, tokens):
    ranks, weights = router.choose(features(model,tokens),ROUTED_K)
    result = []
    edge=PREFIX-1
    for tokens_row, order, log_weights in zip(tokens,ranks.tolist(),weights):
        x=tokens_row[:-1].to(model.device,dtype=torch.long).unsqueeze(0)
        prefix=logits(model,x[:,:edge],((adapters[SHARED],True),))[0].log_softmax(-1)
        components=[]
        for i,w in zip(order,log_weights):
            route=branch(adapters[SHARED],adapters[i],learn_shared=True)
            z=logits(model,x,route)[0][:,edge:]
            components.append(z.log_softmax(-1)+w.to(z))
        result.append(torch.cat((prefix,torch.logaddexp(*components)),dim=1))
    return torch.cat(result)
