"""Allocate frozen-base dreams within the equal half of the training budget."""

import torch

from fixed_core import allocate


def base_teacher_quota(total, batch_minimum, shares):
    """Return one quota per adapter, followed by the frozen teacher."""
    experts = len(shares)
    equal_budget = total // 2
    # Give the base the first remainder slot and keep its share out of traffic.
    base, *counts = allocate(equal_budget, [1] * (experts + 1))
    if min(*counts, base // experts) < batch_minimum:
        raise ValueError(f"{total} slots cannot cover the equal base and adapter partitions")
    weights = [round(share * 1_000_000_000) for share in shares]
    order = sorted(range(experts), key=counts.__getitem__)
    traffic = allocate(total - equal_budget, [weights[owner] for owner in order])
    for owner, count in zip(order, traffic):
        counts[owner] += count
    return [*counts, base]


def split_base_pool(pool, experts):
    """Assign disjoint, equally sized groups of base windows to adapters."""
    sizes = allocate(len(pool[0]), [1] * experts)
    return list(zip(*(values.split(sizes) for values in pool)))


def distillation_targets(teachers, experts, *, dedicated_base=False):
    """Send base dreams to a dedicated adapter or divide them among domain adapters."""
    if dedicated_base:
        return teachers
    base_steps = teachers == experts
    targets = teachers.clone()
    counts = allocate(int(base_steps.sum()), [1] * experts)
    targets[base_steps] = torch.repeat_interleave(torch.arange(experts), torch.tensor(counts))
    return targets
