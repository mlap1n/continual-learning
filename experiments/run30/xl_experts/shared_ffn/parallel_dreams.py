"""Parallel free dreams, using the same ordered CUDA random stream as Run 30."""
import copy
from concurrent.futures import ThreadPoolExecutor

import torch

CHUNK = 16


@torch.no_grad()
def chunk_increment(size, vocab, draws, device):
    rng = torch.Generator(device=device).manual_seed(0)
    torch.randint(0, vocab, (size, 1), generator=rng, device=device)
    start_cost = rng.get_offset()
    weights = torch.ones(size, vocab, device=device, dtype=torch.float32)
    torch.multinomial(weights, 1, generator=rng)
    draw_cost = rng.get_offset()-start_cost
    # The CUDA multinomial kernel advances Philox by tensor shape.
    torch.multinomial(weights, 1, generator=rng)
    if draw_cost <= 0 or rng.get_offset() != start_cost+2*draw_cost:
        raise RuntimeError("Unexpected CUDA multinomial RNG increment")
    return start_cost+draws*draw_cost


def chunk_plan(counts, length, burn, vocab, device):
    draws = length+burn-1
    offsets, plan, offset = {}, [], 0
    for owner, count in enumerate(counts):
        for start in range(0, count, CHUNK):
            size = min(CHUNK, count-start)
            if size not in offsets:
                offsets[size] = chunk_increment(size, vocab, draws, device)
            plan.append((owner, size, offset))
            offset += offsets[size]
    return plan


@torch.no_grad()
def free_chunk(teacher, size, length, burn, vocab, seed, offset, device):
    rng = torch.Generator(device=device).manual_seed(seed)
    rng.set_offset(offset)
    token = torch.randint(0, vocab, (size, 1), generator=rng, device=device)
    tokens = [token]
    logits, past = teacher.logits(token, cache=True, last=True)
    for step in range(length+burn-1):
        token = torch.multinomial(logits[:, -1].float().softmax(-1), 1, generator=rng)
        tokens.append(token)
        if step+1 < length+burn-1:
            logits, past = teacher.logits(token, past=past, last=True)
    return torch.cat(tokens, dim=1)[:, burn:].cpu()


@torch.no_grad()
def generate_shard(model, teacher_type, snapshots, jobs, seed, cfg):
    device = model.device
    current_owner = -1
    teacher = None
    results = []
    with torch.cuda.device(device):
        for number, (owner, size, offset) in jobs:
            if owner != current_owner:
                teacher = None
                teacher = teacher_type(model, copy.deepcopy(snapshots[owner]))
                current_owner = owner
            tokens = free_chunk(
                teacher, size, cfg["dream_len"]+1, cfg["burn"], cfg["vocab"], seed, offset, device
            )
            probs, ids = [], []
            for part in tokens.split(4):
                logits, _ = teacher.logits(part[:, :-1].long().to(device))
                values, indices = logits.softmax(-1).topk(32, dim=-1)
                probs.append(values.cpu())
                ids.append(indices.cpu().to(torch.int32))
            results.append((number, owner, tokens, torch.cat(probs), torch.cat(ids)))
    return results


def generate_parallel(models, teacher_type, snapshots, counts, seed, cfg):
    plan = chunk_plan(counts, cfg["dream_len"]+1, cfg["burn"], cfg["vocab"], models[0].device)
    jobs = list(enumerate(plan))
    with ThreadPoolExecutor(max_workers=len(models)) as executor:
        tasks = [executor.submit(generate_shard, model, teacher_type, snapshots,
                                 jobs[index::len(models)], seed, cfg)
                 for index, model in enumerate(models)]
        results = sorted(row for task in tasks for row in task.result())
    return results


@torch.no_grad()
def verify_sampler(historical, models, teacher_type, snapshot, cfg):
    """Check all three devices plus a partial chunk against the original generator."""
    short = dict(cfg, dream_len=8)
    counts = [CHUNK+3, CHUNK]
    seed = 26611
    device = models[0].device
    rng = torch.Generator(device=device).manual_seed(seed)
    historical.DEV = str(device)
    teacher = teacher_type(models[0], copy.deepcopy(snapshot))
    expected = torch.cat([historical.write_dreams(
        teacher, size, short["dream_len"]+1, short["burn"], short["vocab"], rng, chunk=CHUNK
    ) for size in counts])
    actual = generate_parallel(models, teacher_type, {0: snapshot, 1: snapshot}, counts, seed, short)
    torch.testing.assert_close(torch.cat([row[2] for row in actual]), expected, rtol=0, atol=0)
    for _, _, tokens, values, indices in actual:
        for chunk, saved_values, saved_ids in zip(tokens.split(4), values.split(4), indices.split(4)):
            logits, _ = teacher.logits(chunk[:, :-1].long().to(device))
            v, i = logits.softmax(-1).topk(32, dim=-1)
            torch.testing.assert_close(saved_values, v.cpu(), rtol=2e-4, atol=3e-6)
            torch.testing.assert_close(saved_ids.long(), i.cpu(), rtol=0, atol=0)
