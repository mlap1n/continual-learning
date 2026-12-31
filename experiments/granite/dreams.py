"""Paired teacher generation and KL-prioritized replay for Granite."""
import torch
from torch.nn import functional as F


# Completed real and replay updates. Refreshes at pass boundaries precede the next text step.
REFRESH = ((1, 0), (38, 38), (76, 76), (114, 114), (114, 194))


def grouped_logits(logits, ids):
    """Keep the listed logits and sum all other token probabilities in log space."""
    if ids.shape[:-1] != logits.shape[:-1] or ids.shape[-1] >= logits.shape[-1]:
        raise ValueError("Expected a nonempty vocabulary tail per position")
    tail = logits.scatter(-1, ids, -torch.inf).logsumexp(-1, keepdim=True)
    return torch.cat((logits.gather(-1, ids), tail), dim=-1)


def teacher_targets(logits, k=32):
    ids = logits.topk(k, dim=-1).indices
    # Only the k+1 grouped categories need double precision, not the vocabulary.
    return ids, grouped_logits(logits, ids).double().softmax(-1)


def token_kl(logits, ids, probs):
    """Forward KL over the teacher's top k tokens and one explicit residual bin."""
    if probs.shape != (*ids.shape[:-1], ids.shape[-1] + 1):
        raise ValueError("Cached teacher probabilities must include the tail")
    log_probs = grouped_logits(logits, ids).double().log_softmax(-1)
    target = probs.double()
    target = target / target.sum(-1, keepdim=True)
    return F.kl_div(log_probs, target, reduction="none").sum(-1)


def distill(logits, ids, probs):
    return token_kl(logits, ids, probs).mean().clamp_min(0).to(logits.dtype)


def per_dream(logits, ids, probs):
    return token_kl(logits, ids, probs).mean(-1).clamp_min(0).float()


def draw(counts, batch, priority, rng):
    """Draw 16 uniform windows for B, or 4 uniform then 12 weighted for K."""
    if priority is not None and (
        priority.shape != counts.shape or (priority < 0).any() or not torch.isfinite(priority).all()
    ):
        raise ValueError("Invalid dream priorities")
    allowed = (counts < 5).float()
    if allowed.sum() < batch:
        raise ValueError("Insufficient remaining candidates")
    n = batch if priority is None else batch // 4
    idx = torch.multinomial(allowed, n, generator=rng)
    if n < batch:
        allowed[idx] = 0
        scores = allowed * priority
        k = min(batch - n, int((scores > 0).sum()))
        if k:
            extra = torch.multinomial(scores, k, generator=rng)
            allowed[extra] = 0
            idx = torch.cat([idx, extra])
        if len(idx) < batch:
            idx = torch.cat([idx, torch.multinomial(allowed, batch - len(idx), generator=rng)])
    counts[idx] += 1
    return idx


@torch.no_grad()
def generate(model, allowed, seed, *, smoke=False):
    """Record the teacher before any real updates. Exclude the last 64 diagnostic rows."""
    size, diagnostic, length, burn = (32, 2, 32, 4) if smoke else (2048, 64, 128, 16)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    samples = []
    for start in range(0, size + diagnostic, 64):
        n = min(64, size + diagnostic - start)
        x = allowed[torch.randint(len(allowed), (n, 1), generator=rng, device="cuda")]
        cache, tokens = None, []
        for i in range(burn + length + 1):
            result = model(x, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = result.past_key_values
            x = torch.multinomial(result.logits[:, -1].softmax(-1), 1, generator=rng)
            if i >= burn:
                tokens.append(x)
            del result
        del cache
        samples.append(torch.cat(tokens, 1).cpu())
    rows = torch.cat(samples)
    if len(torch.unique(rows, dim=0)) != len(rows):
        raise ValueError("Duplicate dream would invalidate the reuse limit")
    parts = []
    for x in rows[:size].split(4):
        logits = model(x[:, :-1].cuda(), use_cache=False).logits
        ids, probs = teacher_targets(logits)
        parts.append((ids.cpu(), probs.cpu()))
        del logits
    ids, probs = (torch.cat(t) for t in zip(*parts, strict=True))
    if not torch.isfinite(probs).all():
        raise ValueError("Nonfinite teacher distribution")
    return rows[:size], ids, probs


@torch.no_grad()
def rescore(model, pool):
    if model.training:
        raise ValueError("Priority scoring requires deterministic inference")
    scores = []
    for x, ids, probs in zip(*(v.split(4) for v in pool), strict=True):
        logits = model(x[:, :-1].cuda(), use_cache=False).logits
        scores.append(per_dream(logits, ids.cuda(), probs.cuda()))
        del logits
    return torch.cat(scores).cpu()


def schedule(passes, closing=160, *, smoke=False):
    """Interleave real and replay steps, then replay alone to close the day."""
    refresh = ((1, 0), (1, 1)) if smoke else REFRESH
    text = dream = 0
    for ix in passes:
        for batch in ix.split(16):
            yield "text", batch
            text += 1
            if (text, dream) in refresh:
                yield "refresh", (text, dream)
            yield "dream", None
            dream += 1
        if (text, dream) in refresh:
            yield "refresh", (text, dream)
    for i in range(closing):
        if i and (text, dream) in refresh:
            yield "refresh", (text, dream)
        yield "dream", None
        dream += 1
