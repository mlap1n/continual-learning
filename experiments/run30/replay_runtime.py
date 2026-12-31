"""Single-learner GPT-2 replay and shared window selection for the Docker workers."""

from collections import defaultdict
from statistics import mean
from time import monotonic

import torch
from torch.nn import functional as F


def load_data(path):
    data = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
    samples = torch.load(path.with_name("samples.pt"), weights_only=True, map_location="cpu")
    if samples.shape != (512, 257) or samples.dtype != torch.long or samples.min() < 0 or samples.max() >= 50257:
        raise ValueError("Invalid diagnostic samples")
    data["samples"] = samples
    return data


def spec_dict(spec):
    return {spec: 1.0} if isinstance(spec, str) else spec


def night_windows(data, cfg, day):
    """Advance a separate cursor for each domain in one training cycle."""
    schedule = cfg["schedule_of"]
    if not 1 <= day < len(schedule):
        raise ValueError(f"Day outside schedule: {day}")
    cursors = defaultdict(int)
    for entry in schedule[1:day]:
        for name, fraction in spec_dict(entry).items():
            cursors[name] += round(cfg["day"] * fraction)
    blocks = []
    for name, fraction in spec_dict(schedule[day]).items():
        stream = data["train"][name]
        indices = torch.arange(round(fraction * cfg["day"])) + cursors[name]
        blocks.append(stream.index_select(0, indices.remainder(len(stream))))
    rows = torch.cat(blocks)
    if len(rows) != cfg["day"]:
        raise ValueError("Domain counts do not fill a day")
    return rows


@torch.no_grad()
def dream_target(log_probs, top):
    """Retain teacher probabilities at the selected IDs and rescale the student tail."""
    values, ids = top
    student = log_probs.exp()
    remaining = 1 - student.gather(-1, ids).sum(dim=-1, keepdim=True)
    mass = 1 - values.sum(dim=-1, keepdim=True)
    student.mul_(mass.clamp_min(0) / remaining.clamp_min(1e-6))
    return student.scatter_(-1, ids, values)


class Expert:
    def __init__(self, model, *, frozen=False):
        self.model = model
        self.frozen = frozen
        self.nights = 0

    def params(self):
        return list(self.model.parameters())

    def logits(self, ids, past=None, cache=False, last=False):
        output = self.model(ids, use_cache=cache or past is not None, past_key_values=past)
        hidden = output.last_hidden_state
        if last:
            hidden = hidden[:, -1:]
        return F.linear(hidden, self.model.wte.weight).float(), output.past_key_values

    def lr(self):
        return self.opt.param_groups[0]["lr"]

    def set_lr(self, value):
        for group in self.opt.param_groups:
            group["lr"] = value

    def state(self):
        return dict(full=self.model.state_dict(), opt=self.opt.state_dict(), nights=self.nights,
                    lr=self.lr(), base_lr=self.base_lr)


@torch.no_grad()
def write_dreams(expert, count, length, burn, vocab, rng, chunk):
    """Sample from a random initial token. The burn-in includes that initial token."""
    batches = []
    for start in range(0, count, chunk):
        batch = min(chunk, count - start)
        tokens = torch.empty((batch, burn + length), device=rng.device, dtype=torch.long)
        current = torch.randint(vocab, (batch, 1), generator=rng, device=rng.device)
        tokens[:, :1] = current
        state = None
        for position in range(1, tokens.size(1)):
            scores, state = expert.logits(current, past=state, cache=True, last=True)
            current = torch.multinomial(scores[:, 0].softmax(-1), 1, generator=rng)
            tokens[:, position:position + 1] = current
        batches.append(tokens[:, burn:].cpu())
        del state
    return torch.cat(batches)


def unigram_tables(groups, vocab):
    tables = {}
    for domain, rows in groups.items():
        counts = torch.bincount(rows.long().flatten(), minlength=vocab).double() + 0.5
        tables[domain] = (counts / counts.sum()).log().float()
    return tables


class Store:
    """Diagnostic text windows. These never enter the dream sampler."""

    def __init__(self, capacity, protect=2, *, fifo=False):
        self.capacity = capacity
        self.protect = protect
        self.fifo = fifo
        self.win = None
        self.meta = []

    def __len__(self):
        return len(self.meta)

    def state(self):
        return {"win": self.win, "meta": self.meta}

    def load(self, state):
        self.win, self.meta = state["win"], state["meta"]

    def measure(self, ce):
        if not self.meta:
            return {}
        groups = defaultdict(list)
        for item, loss in zip(self.meta, ce(self.win).tolist(), strict=True):
            item["ce_now"] = loss
            item["fade"] = loss - item["ce0"]
            groups[item["dom"]].append(item["fade"])
        return {key: round(mean(values), 4) for key, values in groups.items()}

    def add(self, rows, owners, domain, day, learner_ce, base_ce):
        excess = max(0, len(self) + len(rows) - self.capacity)
        if excess:
            eligible = list(range(len(self)))
            if not self.fifo:
                eligible = [i for i in eligible if day - self.meta[i]["night"] > self.protect]
                eligible.sort(key=lambda i: self.meta[i]["fade"])
            removed = set(eligible[:excess])
            keep = [i for i in range(len(self)) if i not in removed]
            self.win = self.win[keep]
            self.meta = [self.meta[i] for i in keep]
        entries = zip(owners, learner_ce, base_ce, strict=True)
        room = self.capacity - len(self)
        new = [dict(dom=domain, night=day, owner=int(owner), ce0=float(a),
                    ce_orig=float(b), fade=0.0) for owner, a, b in entries][:room]
        if new:
            block = rows[:len(new)].cpu()
            self.win = block if self.win is None else torch.cat((self.win, block))
            self.meta.extend(new)


def _posterior(observed):
    # The current token must not influence its own mixture weights.
    evidence = F.pad(observed.cumsum(-1)[..., :-1], (1, 0))
    return evidence - evidence.logsumexp(0, keepdim=True)


@torch.no_grad()
def divergence(reference, learner, rows, batch, *, mixture=False):
    """Forward KL in nats per target token. Also score the Bayesian mixture on base samples."""
    plain = mixed = 0.0
    device = learner.model.wte.weight.device
    for part in rows.split(batch):
        x = part.to(device=device, dtype=torch.long)
        p = reference.logits(x[:, :-1])[0].log_softmax(-1)
        q = learner.logits(x[:, :-1])[0].log_softmax(-1)
        prob = p.exp()
        plain += (prob * (p - q)).sum().item()
        if mixture:
            target = x[:, 1:, None]
            observed = torch.stack([v.gather(-1, target).squeeze(-1) for v in (p, q)])
            prior = _posterior(observed).unsqueeze(-1)
            combined = torch.logsumexp(torch.stack((p, q)) + prior, 0)
            mixed += (prob * (p - combined)).sum().item()
            del combined
        del p, q, prob
    size = rows[:, 1:].numel()
    return plain / size, mixed / size


def _scores(log_probs):
    def positions(values):
        return [round(-v.mean().item(), 4) for v in torch.tensor_split(values, [16, 32, 64, 128], dim=1)
                if v.numel()]

    values = log_probs[0]
    if len(log_probs) > 1:
        values = (log_probs + _posterior(log_probs)).logsumexp(0)
    return dict(ce=-values.mean().item(), pos=positions(values),
                experts=[round(-v.mean().item(), 4) for v in log_probs],
                pos_experts=[positions(v) for v in log_probs])


@torch.no_grad()
def evaluate(learner, base, data, cfg, samples, token_lp):
    single, mixed = {}, {}
    for name, rows in data["val"].items():
        current = token_lp(learner, rows, cfg["batch"])
        original = token_lp(base, rows, cfg["batch"])
        single[name] = _scores(current.unsqueeze(0))
        mixed[name] = _scores(torch.stack((original, current)))
    return single, mixed, *divergence(base, learner, samples, 1, mixture=True)


def updates(order, cfg, replay, rng):
    """Use one CPU RNG for shuffles and replay draws in their actual execution order."""
    batch = cfg["batch"]
    if len(order) % batch:
        raise ValueError("Incomplete real batch")
    for _ in range(cfg["passes"]):
        sequence = order[torch.randperm(len(order), generator=rng)]
        for indices in sequence.split(batch):
            yield "text", indices
            if replay:
                yield "dream", torch.randperm(cfg["pool"], generator=rng)[:batch]
    if replay:
        for _ in range(cfg["rem"]):
            yield "rem", torch.randperm(cfg["pool"], generator=rng)[:batch]


def train_day(learner, base, teacher, store, refs, cfg, rows, day, replay, tables,
              *, token_lp, write, stats, learn, seed=0):
    """Run one day on a fixed teacher snapshot. Workers supply the multi-GPU operations."""
    start = monotonic()
    spec = cfg["schedule_of"][day]
    domain = spec if isinstance(spec, str) else "+".join(
        f"{key}{round(weight * 100)}" for key, weight in spec.items()
    )
    batch = cfg["batch"]
    rng = torch.Generator().manual_seed((seed + 1) * 1000003 + day * 7919)
    sampling = torch.Generator(device=learner.model.wte.weight.device)
    sampling.manual_seed((seed + 1) * 2000029 + day * 104729)
    order = torch.randperm(len(rows), generator=rng)
    held, train = order[:cfg["ref"]], order[cfg["ref"]:]

    def ce(x):
        return -token_lp(learner, x, batch).mean(1)

    before = ce(rows)
    baseline = -token_lp(base, rows, batch).mean(1)
    result = dict(night=day, domain=domain, kind=cfg["kind_of"][day], K=1,
                  ce_day=dict(gpt2=baseline.mean().item(), experts=[before.mean().item()]),
                  fade=store.measure(ce), passes=cfg["passes"])
    refs.measure(ce)
    refs.add(rows[held], [0] * len(held), domain, day, before[held], baseline[held])

    generated = monotonic()
    args = (cfg["dream_len"] + 1, cfg["burn"], cfg["vocab"], sampling, cfg["gen_chunk"])
    diagnostics = write(teacher, cfg["hold"], *args)
    if replay:
        pool = write(teacher, cfg["pool"], *args)
        measurements = stats(teacher, pool, batch)
        result["dream_stats"] = {"0": {k: v.float().mean().item() for k, v in measurements.items()}}
        labels = torch.stack([lp[pool.long()].sum(1) for lp in tables.values()]).argmax(0)
        counts = {key: int((labels == i).sum()) for i, key in enumerate(tables)}
        result["dream_kinds"] = {"0": {"free": counts}}
    result["t_gen"] = monotonic() - generated
    times = dict(text=0.0, dreams=0.0)
    steps = dict(text=0, dream=0, rem=0)
    for kind, indices in updates(train, cfg, replay, rng):
        tick = monotonic()
        if kind == "text":
            learn(learner, rows[indices], batch, cfg["clip"])
            times["text"] += monotonic() - tick
        else:
            learn(learner, pool[indices], batch, cfg["clip"], teacher, cfg["targets"])
            times["dreams"] += monotonic() - tick
        steps[kind] += 1
    learner.nights += 1
    learner.opt.zero_grad(set_to_none=True)
    result.update(t_text=times["text"], t_dreams=times["dreams"],
                  **{f"{key}_batches": count for key, count in steps.items()})
    kl, _ = divergence(teacher, learner, diagnostics, 2)
    result["kl_bed"] = {"0": round(kl, 6)}
    sample = train[torch.randperm(len(train), generator=rng)[:cfg["admit"]]]
    store.add(rows[sample], [0] * len(sample), domain, day, ce(rows[sample]), baseline[sample])
    result["seconds"] = monotonic() - start
    return result
