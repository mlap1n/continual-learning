"""Selective native FFN updates for GraniteMoE in Transformers 4.57.6."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn


class SelectiveProjection(nn.Module):
    """Keep the original packed weights read-only, optimizing one complete slice."""

    def __init__(self, packed, index):
        super().__init__()
        self.register_buffer("base", packed.weight.detach(), persistent=False)
        self.index = index
        self.selected = nn.Parameter(self.base[index].clone())

    def forward(self, inputs, expert_size):
        chunks = inputs.split(expert_size, dim=0)
        return torch.cat(
            [
                F.linear(x, self.selected if i == self.index else self.base[i])
                for i, x in enumerate(chunks)
            ],
            dim=0,
        )


def install(model, mask):
    model.requires_grad_(False)
    pairs = []
    for layer, index in mask.items():
        block = model.model.layers[layer].block_sparse_moe
        block.input_linear = SelectiveProjection(block.input_linear, index)
        block.output_linear = SelectiveProjection(block.output_linear, index)
        pairs.append((block.input_linear.selected, block.output_linear.selected))
    return pairs


@contextmanager
def routing(model, layers, batch):
    """Average top-8 router mass over input positions, counting skipped experts as zero."""
    values = []

    def observe(module, args, outputs):
        logits = outputs[-1].detach()
        scores, indices = logits.topk(module.top_k, dim=-1)
        route = torch.zeros_like(logits).scatter_(1, indices, scores.softmax(-1))
        values.append(route.view(batch, -1, route.shape[-1]).mean(1))

    hooks = [
        model.model.layers[i].block_sparse_moe.router.register_forward_hook(observe) for i in layers
    ]
    try:
        yield values
    finally:
        for hook in hooks:
            hook.remove()


def select(nl, de):
    return torch.minimum(nl, de).argmax(-1).tolist()


@torch.no_grad()
def calibrate(model, data):
    """Select the expert with the largest minimum mean weight across both languages."""
    layers = range(12, 24)
    means = []
    for language in ("nl", "de"):
        batches = []
        for x in data[language + "_cal"].split(2):
            with routing(model, layers, len(x)) as routes:
                model.model(x[:, :-1].cuda(), use_cache=False)
            batches.append(torch.stack(routes, 1).cpu())
        means.append(torch.cat(batches).mean(0))
    return dict(zip(layers, select(*means), strict=True))
