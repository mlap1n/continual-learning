"""Evaluate and generate with sparse mixtures on the shared frozen backbone."""

from time import monotonic

import torch
from torch.nn import functional as F

from adaptive_router import mixture_logp
from fixed_core import DOMAINS, PREFIX
from shared_lora import SHARED, common_logits

ROUTER_TARGET_START = 63


@torch.no_grad()
def expert_scores(model, head, rows):
    for part in rows.split(4):
        ids = part.to(model.device, dtype=torch.long)
        hidden = model.transformer(ids[:, :-1], use_cache=False).last_hidden_state
        features = hidden[:, :PREFIX].mean(1).cpu()
        base = head.base(hidden)
        targets = ids[:, 1:]
        base_lp = -F.cross_entropy(base.transpose(1, 2), targets, reduction="none")
        common = base + head.adapters[SHARED](hidden)
        shared_lp = -F.cross_entropy(common.transpose(1, 2), targets, reduction="none")
        experts = [
            -F.cross_entropy((common + adapter(hidden)).transpose(1, 2), targets, reduction="none").cpu()
            for adapter in head.adapters[:SHARED]
        ]
        yield features, torch.stack(experts, dim=1), base_lp.cpu(), shared_lp.cpu()


def fit_cost_router(exp):
    features, losses = [], []
    for x, logp, _, _ in expert_scores(exp.model, exp.head, exp.router.replay_windows()):
        features.append(x)
        losses.append(-logp[:, :, ROUTER_TARGET_START:].mean(-1))
    exp.router.fit(torch.cat(features), torch.cat(losses))


def mixed_log_distribution(base_logits, hidden, adapters, ranking, log_weights):
    mixed = None
    for owner, log_weight in zip(ranking.tolist(), log_weights):
        logits = base_logits + adapters[owner](hidden)
        component = logits.log_softmax(-1) + log_weight.to(logits)
        mixed = component if mixed is None else torch.logaddexp(mixed, component)
    return mixed


@torch.no_grad()
def routed_generate(model, head, router, prefix, count, *, k=2, generator=None):
    """Sample one continuation after a prefix of at least 16 tokens."""
    if prefix.ndim != 1 or len(prefix) < PREFIX or count < 0 or k not in (2, 3):
        raise ValueError("Provide at least 16 prefix tokens, a nonnegative length and k=2 or 3")
    tokens = prefix.to(model.device, dtype=torch.long).unsqueeze(0)
    state = model.transformer(tokens, use_cache=True)
    features = state.last_hidden_state[:, :PREFIX].mean(1).cpu()
    ranking, log_weights = router.choose(features, k)
    generated = []
    for step in range(count):
        hidden = state.last_hidden_state[:, -1]
        logp = mixed_log_distribution(common_logits(head, hidden), hidden, head.adapters, ranking[0], log_weights[0])
        token = torch.multinomial(logp.exp(), 1, generator=generator)
        generated.append(token)
        if step + 1 < count:
            state = model.transformer(token, past_key_values=state.past_key_values, use_cache=True)
    return torch.cat([tokens, *generated], dim=1).squeeze(0)


@torch.no_grad()
def evaluate_adaptive(exp, windows=None):
    started = monotonic()
    sets = {}
    experts = SHARED
    validation = exp.data["val"] if windows is None else windows
    for domain, rows in validation.items():
        rows = rows[:exp.val_n] if windows is None else rows
        target = DOMAINS.index(domain) if domain in DOMAINS else None
        metrics = {}
        votes = torch.zeros(experts, dtype=torch.long)
        weights = torch.zeros((2, experts), dtype=torch.float64)
        correct = 0

        def record(key, value):
            metrics.setdefault(key, []).append(value.double().cpu())

        for features, logp, base_lp, shared_lp in expert_scores(exp.model, exp.head, rows):
            if target is not None:
                correct += int((exp.router.domain.choose(features) == target).sum())
                record("oracle_ce", -logp[:, target].mean(1))
                record("oracle_suffix", -logp[:, target, PREFIX-1:].mean(1))
            record("base_ce", -base_lp.mean(1))
            record("shared_ce", -shared_lp.mean(1))
            record("best_suffix", -logp[:, :, PREFIX-1:].mean(2).max(1).values)
            for k, name in ((1, "top1"), (2, "routed"), (3, "top3")):
                rank, log_weights = exp.router.choose(features, k)
                tail = mixture_logp(logp[:, :, PREFIX-1:], rank, log_weights)
                whole = torch.cat((shared_lp[:, :PREFIX-1], tail), dim=1)
                record(f"{name}_ce", -whole.mean(1))
                record(f"{name}_suffix", -tail.mean(1))
                if k == 2:
                    votes += rank[:, 0].bincount(minlength=experts)
                if k in (2, 3):
                    weights[k-2].scatter_add_(0, rank.flatten(), log_weights.exp().flatten())
        result = {key: float(torch.cat(values).mean()) for key, values in metrics.items()}
        result["route_counts"] = {str(i): count for i, count in enumerate(votes.tolist())}
        result["top2_weighted_calls"], result["top3_weighted_calls"] = weights.tolist()
        if target is not None:
            result["route_accuracy"] = int(votes[target])/len(rows)
            result["domain_head_accuracy"] = correct/len(rows)
        sets[domain] = result

    if windows is not None:
        return dict(sets=sets, eval_s=monotonic()-started)
    drift_sum, drift_tokens = 0., 0
    device = exp.model.device
    for rows in exp.data["samples"][:exp.drift_n, :257].split(2):
        ids = rows[:, :-1].to(device, dtype=torch.long)
        hidden = exp.model.transformer(ids, use_cache=False).last_hidden_state
        rank, log_weights = exp.router.choose(hidden[:, :PREFIX].mean(1).cpu(), 2)
        base_logits = exp.head.base(hidden)
        base_lp = base_logits.log_softmax(-1)
        common = base_logits + exp.head.adapters[SHARED](hidden)
        for i in range(len(rows)):
            current = mixed_log_distribution(common[i,PREFIX-1:], hidden[i,PREFIX-1:], exp.head.adapters,
                                             rank[i], log_weights[i])
            prefix_lp = common[i,:PREFIX-1].log_softmax(-1)
            current = torch.cat((prefix_lp,current))
            drift_sum += float((base_lp[i].exp() * (base_lp[i] - current)).sum())
        drift_tokens += ids.numel()
    return dict(sets=sets, kl_to_initial=drift_sum / drift_tokens, eval_s=monotonic()-started)
