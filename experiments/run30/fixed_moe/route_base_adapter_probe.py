"""Measure the sixth adapter's contribution using frozen checkpoints and fresh text."""

import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

import replay_runtime as run30
from adaptive_router import AdaptiveRouter, RANK, TEMPERATURE, mixture_logp, routing_weights
from fixed_core import DOMAINS, PREFIX, LoRAHead
from route_noise_probe import fresh_sets
from train import MODEL, OUT, REFERENCE, SHA, digest, dump, frozen_model, token_loss


def load_day(path, records, name, model):
    checkpoint = path / name
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    day = saved["records"][-1]["day"]
    identity = saved["identity"]
    if (identity["arm"], identity["seed"], identity["smoke"], identity["inputs"],
            identity.get("base_lora")) != ("adaptive", 0, False, SHA, True):
        raise ValueError(f"Unexpected checkpoint protocol for {name}")
    if saved["records"] != records[:day + 1] or (name == "last.pt" and day != records[-1]["day"]):
        raise ValueError(f"Checkpoint day disagrees with durable records: {name}")
    sha = digest(checkpoint)
    if name == "day38.pt":
        metadata = json.loads((path / "day38.json").read_bytes())
        if metadata["checkpoint_sha256"] != sha or metadata["day"] != day or day != 38:
            raise ValueError("Pinned day-38 hash differs")

    head = LoRAHead(model.lm_head, [RANK] * (len(DOMAINS) + 1))
    head.adapters.load_state_dict(saved["adapters"])
    router = AdaptiveRouter(len(DOMAINS), model.config.n_embd, 257, admit_base=True)
    router.load_state_dict(saved["router"])
    norms = []
    for adapter in head.adapters:
        down, up = adapter.down.weight.detach().double(), adapter.up.weight.detach().double()
        norms.append(float(((up.T @ up) * (down @ down.T)).sum().clamp_min(0).sqrt()))
    return day, head.eval().requires_grad_(False), router.eval().requires_grad_(False), sha, norms


@torch.no_grad()
def score_set(model, checkpoints, domain, rows):
    base_totals = []
    per_day = {}
    device = model.device
    domain_idx = DOMAINS.index(domain) if domain in DOMAINS else None
    for part in rows.split(4):
        ids = part.to(device, dtype=torch.long)
        h = model.transformer(ids[:, :-1], use_cache=False).last_hidden_state
        features = h[:, :PREFIX].mean(1).cpu()
        tail = h[:, PREFIX - 1:]
        base = model.lm_head(tail)
        targets = ids[:, PREFIX:]
        base_totals.append(token_loss(base, targets).mean(1).double().cpu())
        for day, head, router, _, _ in checkpoints:
            expected = router.expected(features)
            logp = torch.stack(
                [-token_loss(base + adapter(tail), targets).cpu() for adapter in head.adapters], dim=1
            )
            metrics = per_day.setdefault(str(day), {})

            def record(key, value):
                metrics.setdefault(key, []).append(value.double().cpu())

            record("base_lora", -logp[:, -1].double().mean(1))
            if domain_idx is not None:
                record("known_domain", -logp[:, domain_idx].double().mean(1))
            for k in (2, 3):
                rank, log_weights = router.choose(features, k)
                rank5, log_weights5 = routing_weights(expected[:, :len(DOMAINS)], k, TEMPERATURE)
                loss6 = -mixture_logp(logp, rank, log_weights).mean(1)
                loss5 = -mixture_logp(logp, rank5, log_weights5).mean(1)
                record(f"top{k}_six", loss6)
                record(f"top{k}_five", loss5)
                record(f"top{k}_delta_six_minus_five", loss6 - loss5)
                is_base = rank == len(DOMAINS)
                record(f"top{k}_base_weight", (log_weights.exp() * is_base).sum(1))
                record(f"top{k}_base_in_mix", is_base.any(1))
                record(f"top{k}_base_first", is_base[:, 0])
    report = {day: {key: float(torch.cat(values).mean()) for key, values in measures.items()}
              for day, measures in per_day.items()}
    return dict(windows=len(rows), base_nll=float(torch.cat(base_totals).mean()), days=report)


def main():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.76, 0)
    settings = REFERENCE / "settings30.json"
    cache = REFERENCE / "data30_gpt2-medium_T256.pt"
    for path in (settings, cache, MODEL / "model.safetensors", Path(run30.__file__)):
        if digest(path) != SHA[path.name]:
            raise ValueError(f"Unexpected digest: {path}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    data = torch.load(cache, mmap=True, weights_only=True)
    cfg = json.loads(settings.read_bytes())["A"]
    rows, selection, external_sources = fresh_sets(data, cfg, OUT / "input" / "external", tokenizer)
    print(f"fresh windows per domain: { {name: len(x) for name, x in rows.items()} }", flush=True)
    model = frozen_model("cuda:0")
    src = OUT / "input" / "checkpoints"
    records = json.loads((src / "records.json").read_bytes())
    checkpoints = [load_day(src, records, name, model) for name in ("day38.pt", "last.pt")]
    if checkpoints[0][0] >= checkpoints[1][0]:
        raise ValueError("A later checkpoint is required")
    sets = {}
    for domain, windows in rows.items():
        sets[domain] = score_set(model, checkpoints, domain, windows)
        print(f"evaluated {domain}: {len(windows)} windows", flush=True)
    dump(OUT / "comparison.json", dict(
        checkpoint_sha256={str(day): sha for day, _, _, sha, _ in checkpoints},
        adjustment_frobenius_norm={str(day): norms for day, _, _, _, norms in checkpoints},
        input_sha256=SHA, selection=selection, external_sources=external_sources,
        prefix_tokens=PREFIX, first_scored_token=17, sets=sets))
    print("base adapter contribution evaluated", flush=True)


if __name__ == "__main__":
    main()
