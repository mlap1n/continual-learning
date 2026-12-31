"""Numerical helpers for GPT-2 dream sampling and distillation."""

import math

import torch


def next_tokens(windows):
    """Return model inputs and aligned next-token labels."""
    if windows.ndim != 2 or windows.size(1) < 2:
        raise ValueError("expected a batch of token windows with at least two columns")
    return windows[:, :-1], windows[:, 1:]


@torch.no_grad()
def write_pool(writer, count, *, window_tokens, burn_tokens, seed, chunk_size=512, use_cache=True):
    """Sample full-softmax continuations from a fixed GPT-2 writer."""
    if writer.training:
        raise ValueError("dream writer must use evaluation mode")
    if min(count, window_tokens, chunk_size) < 1 or burn_tokens < 0:
        raise ValueError("invalid dream pool shape")
    device = next(writer.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    vocab_size = writer.config.vocab_size
    chunks = []
    for start in range(0, count, chunk_size):
        batch_size = min(chunk_size, count - start)
        tokens = [torch.randint(vocab_size, (batch_size, 1), device=device, generator=rng)]
        cache = None
        for _ in range(window_tokens + burn_tokens - 1):
            inputs = tokens[-1] if use_cache else torch.cat(tokens, dim=1)
            out = writer(inputs, use_cache=use_cache, past_key_values=cache)
            cache = out.past_key_values
            distribution = out.logits[:, -1].float().softmax(dim=-1)
            tokens.append(torch.multinomial(distribution, 1, generator=rng))
        chunks.append(torch.cat(tokens[burn_tokens:], dim=1).cpu())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def teacher_topk(teacher, windows, k=32):
    """Return the frozen teacher's top probabilities and token IDs for each prediction."""
    if teacher.training:
        raise ValueError("teacher must use evaluation mode")
    inputs, _ = next_tokens(windows)
    logits = teacher(inputs.to(next(teacher.parameters()).device), use_cache=False).logits
    return logits.float().softmax(dim=-1).topk(k, dim=-1)


def dream_cross_entropy(student_logits, values, indices):
    """Apply the teacher's top-k values and spread residual mass over the learner's tail."""
    log_probs = student_logits.float().log_softmax(dim=-1)
    indices = indices.to(log_probs.device)
    values = values.detach().to(log_probs.device)
    student = log_probs.detach().exp()
    mass = (1 - values.sum(dim=-1, keepdim=True)).clamp_min(0)
    tail = (1 - student.gather(-1, indices).sum(dim=-1, keepdim=True)).clamp_min(1e-6)
    target = (student * (mass / tail)).scatter_(-1, indices, values)
    return -(target * log_probs).sum(dim=-1).mean()


@torch.no_grad()
def update_ema(teacher, student, *, tau, step_succeeded):
    """Advance the teacher exactly once when the corresponding optimizer step succeeds."""
    if not step_succeeded:
        return
    if not math.isfinite(tau) or tau < 1:
        raise ValueError("EMA time constant must be finite and at least one step")
    averages = dict(teacher.named_parameters())
    current = dict(student.named_parameters())
    if averages.keys() != current.keys():
        raise ValueError("student and EMA teacher parameters do not match")
    for name, average in averages.items():
        average.lerp_(current[name].detach(), 1 / tau)
