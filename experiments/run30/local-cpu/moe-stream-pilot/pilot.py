"""Task-free CPU pilot with LoRA experts on the frozen GPT-2 Medium output head."""
import os
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parent
REFERENCE = LOCAL.parent
CACHE = REFERENCE / "run30_gpt2medium/data30_gpt2-medium_T256.pt"
CACHE_SHA = "20e903bceabe9c281cb155253b91712bda9495c9cb872b78fd1f41998b59a4c2"
MODEL = LOCAL / "gpt2-medium-6dcaa7a"
MODEL_SHA = "fc5a354a19255ad494f3d71549390baca1ccf61d1d822b9408971705c687c9cd"
PREFIX, LENGTH = 16, 65
PREDICTIONS = (15, 31, 47, 63)
CALIBRATION, PHASE_SIZE, EVAL_SIZE = 16, 64, 24
PHASES = ("code", "german", "code", "pubmed", "german")
DOMAINS = tuple(dict.fromkeys(PHASES))
MODES = ("single", "fixed", "growing")
SEEDS = (0, 1)
CAP, RANK = 3, 4
LR, PATIENCE = 0.001, 4


class Expert(nn.Module):
    def __init__(self, width, vocab, rank):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, vocab, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden):
        return self.up(self.down(hidden))


def unit(vector):
    return F.normalize(vector, dim=-1)


class Router:
    @property
    def expert_count(self):
        return len(self.centers)

    def __init__(self, mode, history, cap, threshold, patience):
        self.mode, self.cap, self.threshold, self.patience = mode, cap, threshold, patience
        self.centers = [unit(history.mean(0))]
        self.pending = []
        if mode == "fixed":
            chosen = [self.choose_farthest(history)]
            self.centers = [history[chosen[0]].clone()]
            while len(self.centers) < cap:
                chosen.append(self.choose_farthest(history, chosen))
                self.centers.append(history[chosen[-1]].clone())

    def choose_farthest(self, history, used=()):
        distances = 1 - (history @ torch.stack(self.centers).T).amax(dim=1)
        if used:
            distances[list(used)] = -float("inf")
        return distances.argmax().item()

    def choose(self, point, experts=None):
        return (torch.stack(self.centers) @ point).argmax().item()

    def observe(self, point, chosen, experts=None):
        if self.mode == "growing" and len(self.centers) < self.cap:
            if 1 - (self.centers[chosen] @ point).item() > self.threshold:
                if self.pending and 1 - (unit(torch.stack(self.pending).mean(0)) @ point).item() > self.threshold:
                    self.pending.clear()
                self.pending.append(point)
                if len(self.pending) == self.patience:
                    self.centers.append(unit(torch.stack(self.pending).mean(0)))
                    self.pending.clear()
                    return len(self.centers) - 1
                return chosen
            self.pending.clear()
        if self.mode != "single":
            self.centers[chosen] = unit(0.9 * self.centers[chosen] + 0.1 * point)
        return chosen


def verified_hash(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected digest: {path}")
    return actual


def shingles(row):
    tokens = row.numpy()
    return {tokens[i:i + 32].tobytes() for i in range(len(tokens) - 31)}


def select(cache, seed):
    rng = torch.Generator().manual_seed(seed)
    sampled = {name: torch.randperm(len(cache["train"][name]), generator=rng).tolist() for name in DOMAINS}
    offsets = dict.fromkeys(DOMAINS, 0)
    offsets[PHASES[0]] = CALIBRATION
    calibration = cache["train"][PHASES[0]][sampled[PHASES[0]][:CALIBRATION]]
    streams, indices = [], []
    for name in PHASES:
        begin = offsets[name]
        picked = sampled[name][begin:begin + PHASE_SIZE]
        offsets[name] += PHASE_SIZE
        indices.append(picked)
        streams.append(cache["train"][name][picked])
    observed = set().union(*(shingles(row) for row in torch.cat([calibration, *streams])))
    assert len(set(row.numpy().tobytes() for row in torch.cat([calibration, *streams]))) == CALIBRATION + sum(map(len, streams))
    validation, val_indices = {}, {}
    for name in DOMAINS:
        chosen = [i for i, row in enumerate(cache["val"][name]) if observed.isdisjoint(shingles(row))][:EVAL_SIZE]
        if len(chosen) != EVAL_SIZE:
            raise ValueError(f"Too few disjoint validation windows for {name}")
        val_indices[name] = chosen
        validation[name] = cache["val"][name][chosen]
    return calibration, streams, validation, {"training": indices, "validation": val_indices,
                                                "calibration": sampled[PHASES[0]][:CALIBRATION]}


@torch.no_grad()
def encode(model, rows):
    route, hidden, logits = [], [], []
    for batch in rows[:, :LENGTH].split(8):
        states = model.transformer(batch[:, :-1], use_cache=False).last_hidden_state
        route.append(unit(states[:, :PREFIX].mean(dim=1)))
        picked = states[:, list(PREDICTIONS)].contiguous()
        hidden.append(picked)
        logits.append(model.lm_head(picked))
    targets = rows[:, [i+1 for i in PREDICTIONS]]
    return tuple(zip(torch.cat(route), torch.cat(hidden), torch.cat(logits), targets, strict=True))


def loss(expert, item):
    _, features, base, target = item
    return F.cross_entropy(base + expert(features), target)


@torch.no_grad()
def evaluate(router, experts, dataset):
    result = {}
    for name, examples in dataset.items():
        nll, oracle, routes = [], [], Counter()
        for item in examples:
            chosen = router.choose(item[0], experts)
            values = [loss(expert, item).item() for expert in experts]
            nll.append(values[chosen])
            oracle.append(min(values))
            routes[chosen] += 1
        result[name] = {"nll": mean(nll), "oracle_nll": mean(oracle),
                        "regret": mean(nll) - mean(oracle), "routes": dict(routes)}
    return result


def fit(mode, history, stream, validation, seed, *, router=None, phase_labels=PHASES):
    started = perf_counter()
    torch.manual_seed(seed + 1049)
    width, vocab = stream[0][0][1].shape[-1], stream[0][0][2].shape[-1]
    if router is None:
        distances = 1 - history @ unit(history.mean(0))
        threshold = max(0.06, torch.quantile(distances, 0.95).item() + 0.03)
        router = Router(mode, history, CAP, threshold, PATIENCE)
    experts, optimizers = [], []
    rank = CAP * RANK if mode == "single" else RANK

    def add_expert():
        expert = Expert(width, vocab, rank)
        experts.append(expert)
        optimizers.append(torch.optim.AdamW(expert.parameters(), lr=LR, weight_decay=0.0))

    for _ in range(router.expert_count):
        add_expert()
    initial = evaluate(router, experts, validation)
    def step(item):
        point = item[0]
        chosen = router.choose(point, experts)
        value = loss(experts[chosen], item)
        prediction_nll = value.item()
        updating = router.observe(point, chosen, experts)
        grew = updating == len(experts)
        if grew:
            add_expert()
            value = loss(experts[updating], item)
        if not torch.isfinite(value):
            raise ValueError("Nonfinite training loss")
        optimizer = optimizers[updating]
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        optimizer.step()
        return prediction_nll, chosen, updating, grew

    records, births, optim_seconds = [], [], 0.0
    seen = 0
    for phase, (domain, examples) in enumerate(zip(phase_labels, stream, strict=True)):
        nll, routes, trained = [], Counter(), Counter()
        for item in examples:
            tick = perf_counter()
            value, chosen, updating, grew = step(item)
            optim_seconds += perf_counter() - tick
            seen += 1
            if grew:
                births.append({"step": seen, "expert": updating, "phase": phase + 1})
            nll.append(value)
            routes[chosen] += 1
            trained[updating] += 1
        record = {"phase": phase + 1, "domain": domain, "prequential_nll": mean(nll),
                  "routes_before_update": dict(routes), "updated": dict(trained), "experts": len(experts),
                  "held_out": evaluate(router, experts, validation)}
        records.append(record)
        print(f"{seed=} {mode} {phase+1}/5 nll={record['prequential_nll']:.4f} experts={len(experts)}", flush=True)
    final = records[-1]["held_out"]
    return {"seed": seed, "mode": mode, "threshold": router.threshold, "initial": initial, "phases": records,
            "births": births, "prequential_nll": mean(p["prequential_nll"] for p in records),
            "final_mean_nll": mean(v["nll"] for v in final.values()),
            "final_mean_oracle_nll": mean(v["oracle_nll"] for v in final.values()),
            "trainable_parameters": sum(p.numel() for expert in experts for p in expert.parameters()),
            "active_parameters": sum(p.numel() for p in experts[0].parameters()),
            "online_seconds": optim_seconds, "wall_seconds": perf_counter() - started}


def main():
    from transformers import AutoModelForCausalLM, __version__ as transformers_version

    result_path = HERE / "results.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    start = perf_counter()
    torch.set_num_threads(int(os.environ.get("CL_CPU_THREADS", "8")))
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    verified_hash(CACHE, CACHE_SHA)
    verified_hash(MODEL / "model.safetensors", MODEL_SHA)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.float32, attn_implementation="sdpa",
    ).eval().requires_grad_(False)
    assert model.device.type == "cpu"
    cache = torch.load(CACHE, weights_only=True, map_location="cpu", mmap=True)
    cases, source = [], {}
    for seed in SEEDS:
        tick = perf_counter()
        calibrate, stream, val, selection = select(cache, seed)
        features = encode(model, torch.cat([calibrate, *stream, *val.values()]))
        history = torch.stack([v[0] for v in features[:CALIBRATION]])
        offset = CALIBRATION + len(PHASES) * PHASE_SIZE
        feed = [features[i:i+PHASE_SIZE] for i in range(CALIBRATION, offset, PHASE_SIZE)]
        evaluation_sets = {name: features[offset + i*EVAL_SIZE:offset+(i+1)*EVAL_SIZE]
                           for i, name in enumerate(val)}
        source[seed] = {"indices": selection, "feature_seconds": perf_counter() - tick}
        print(f"{seed=} features ready {source[seed]['feature_seconds']:.1f} s", flush=True)
        for mode in MODES:
            cases.append(fit(mode, history, feed, evaluation_sets, seed))
        del features, history, feed, evaluation_sets
    payload = {"device": "cpu", "dtype": "float32", "torch": torch.__version__,
               "transformers": transformers_version, "cache_sha256": CACHE_SHA, "model_sha256": MODEL_SHA,
               "seed_count": len(SEEDS), "phase_labels_for_evaluation_only": PHASES, "source": source,
               "phase_examples": PHASE_SIZE, "eval_per_domain": EVAL_SIZE, "prefix_tokens": PREFIX,
               "window_tokens": LENGTH, "prediction_positions": PREDICTIONS, "expert_cap": CAP,
               "multi_expert_rank": RANK, "single_rank": CAP * RANK, "lr": LR, "patience": PATIENCE,
               "wall_seconds": perf_counter() - start, "cases": cases}
    stage = result_path.with_suffix(".tmp")
    stage.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    stage.replace(result_path)


if __name__ == "__main__":
    main()
