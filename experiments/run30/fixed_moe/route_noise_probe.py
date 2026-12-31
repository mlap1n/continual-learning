"""Compare clean and perturbed routes without changing the scored text or weights."""

import gzip
import hashlib
from itertools import islice
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

import replay_runtime as run30
from adaptive_router import AdaptiveRouter, RANK, mixture_logp
from fixed_core import DOMAINS, PREFIX
from route_cost_probe import daily_reference
from route_probe import EXTERNAL, SHINGLE, load_adapter, overlap_filter, shingles, train_stream
from train import MODEL, OUT, REFERENCE, SHA, digest, dump, frozen_model, token_loss

WIDTH = 257
NOISE_TOKENS = 8
EXTERNAL_LIMIT = 128
NOISE = {
    "greeting": (
        "Hello there, good morning to everyone in the chat!",
        "Hi, how are you doing on this lovely morning?",
        "Hey, nice to see you again. How is your day?",
    ),
    "stock": (
        "Okay, thanks for checking in. There are no updates yet.",
        "I see what you mean. Thanks for getting back to me.",
        "Please let me know when there is any further news.",
    ),
    "offtopic": (
        "The bus stops by the station once every hour.",
        "A blue umbrella was left outside near the door.",
        "She added some salt and pepper to the soup.",
    ),
}


def parquet_text(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["text"]):
        yield from batch.column(0).to_pylist()


def text_source(name, path):
    if name == "c4":
        with gzip.open(path, "rt", encoding="utf-8") as file:
            for line in file:
                yield json.loads(line)["text"]
        return
    rows = parquet_text(path)
    if name == "pile":
        yield from islice(rows, 512, None)
        return
    # WikiText stores articles as short lines rather than one article per row.
    rows = islice(rows, 512, None)
    while block := list(islice(rows, 32)):
        yield "\n".join(block)


def external_windows(name, path, tokenizer):
    candidates = []
    for doc in text_source(name, path):
        tokens = tokenizer.encode(doc, add_special_tokens=False, verbose=False)
        complete = len(tokens) // WIDTH
        for index in islice(range(complete), 4 if name != "web" else 24):
            start = index * WIDTH
            candidates.append(tokens[start:start + WIDTH])
        if len(candidates) >= 512:
            break
    return torch.tensor(candidates, dtype=torch.int32)


def fresh_sets(data, cfg, external, tokenizer):
    manifest = Path("/audit/manifest.json")
    if manifest.is_file():
        from windows import benchmark
        specification = json.loads(manifest.read_bytes())
        return dict(benchmark()), specification["fresh"], specification["external_sources"]
    fit, _ = train_stream(data, cfg, seed=0)
    candidates = {key.removeprefix("fresh_"): rows for key, rows in daily_reference(data, cfg).items()}
    specs = json.loads((external / "sources.json").read_bytes())
    for name in EXTERNAL:
        path = external / specs[name]["file"]
        if path.stat().st_size != specs[name]["size"]:
            raise ValueError(f"Unexpected download size: {path}")
        specs[name]["sha256"] = digest(path)
        candidates[name] = external_windows(name, path, tokenizer)
    excluded = torch.cat([fit, *data["val"].values()])
    _, masks = overlap_filter(excluded, candidates)
    seen = set()
    rows_by_domain, selection = {}, {}
    for domain, rows in candidates.items():
        chosen = []
        for i in masks[domain].nonzero().flatten().tolist():
            keys = set(shingles(rows[i]))
            if seen.isdisjoint(keys):
                chosen.append(rows[i])
                seen.update(keys)
                if domain in EXTERNAL and len(chosen) == EXTERNAL_LIMIT:
                    break
        if not chosen:
            raise ValueError(f"No fresh windows for {domain}")
        rows_by_domain[domain] = torch.stack(chosen)
        selection[domain] = dict(candidates=len(rows), passed_overlap=int(masks[domain].sum()), kept=len(chosen),
                                 sha256=hashlib.sha256(rows_by_domain[domain].numpy().tobytes()).hexdigest())
    return rows_by_domain, selection, specs


def load_arm(name, model):
    path = OUT / "input" / name
    meta = json.loads((path / "complete.json").read_bytes())
    identity = meta["identity"]
    if (identity["arm"], identity["seed"], identity["smoke"], identity["traffic_top_k"],
            identity.get("uniform_dreams", False), identity.get("half_uniform_dreams", False)) != (
                "adaptive", 0, False, 2, name == "uniform", name == "half"):
        raise ValueError(f"Wrong adaptive checkpoint: {path}")
    head, saved_router, checkpoint_sha = load_adapter(path, [RANK] * len(DOMAINS), model)
    router = AdaptiveRouter(len(DOMAINS), model.config.n_embd, WIDTH)
    router.load_state_dict(saved_router)
    if not router.ready.item():
        raise ValueError(f"Router has not been fitted: {name}")
    return head, router.eval().requires_grad_(False), checkpoint_sha


def encode_noise(tokenizer):
    encoded = {case: [tokenizer.encode(text, add_special_tokens=False)[:NOISE_TOKENS] for text in phrases]
               for case, phrases in NOISE.items()}
    if any(len(ids) != NOISE_TOKENS for group in encoded.values() for ids in group):
        raise ValueError("A noise phrase is shorter than its token budget")
    return encoded


def record_scores(metrics, name, k, logp, router, features):
    cases = {}
    for case, x in features.items():
        ranking, log_weights = router.choose(x, k)
        loss = -mixture_logp(logp, ranking, log_weights).mean(dim=1)
        cases[case] = (loss, ranking)
    clean_loss, clean_rank = cases["clean"]
    rows = metrics.setdefault(f"{name}_top{k}", {})
    for case, (loss, rank) in cases.items():
        changed_set = (rank.sort(1).values != clean_rank.sort(1).values).any(dim=1)
        rows.setdefault(case, []).append(torch.stack((loss, loss - clean_loss,
                                                       (rank[:, 0] != clean_rank[:, 0]).double(),
                                                       changed_set.double()), dim=1))


@torch.no_grad()
def score_set(model, arms, rows, noise):
    metrics, base_nll = {}, []
    device = model.device
    for start in range(0, len(rows), 4):
        ids = rows[start:start + 4].to(device, dtype=torch.long)
        h = model.transformer(ids[:, :-1], use_cache=False).last_hidden_state
        features = {"clean": h[:, :PREFIX].mean(1).cpu()}
        noisy_prefixes = []
        for phrases in noise.values():
            prefix = ids[:, :PREFIX].clone()
            prefix[:, :NOISE_TOKENS] = torch.tensor(
                [phrases[i % len(phrases)] for i in range(start, start + len(ids))],
                device=device, dtype=torch.long)
            noisy_prefixes.append(prefix)
        noisy_hidden = model.transformer(torch.cat(noisy_prefixes), use_cache=False).last_hidden_state
        for case, x in zip(noise, noisy_hidden.mean(1).cpu().split(len(ids))):
            features[case] = x
        # The model scores the same clean context and targets for every router condition.
        tail = h[:, PREFIX - 1:]
        targets = ids[:, PREFIX:]
        base = model.lm_head(tail)
        base_nll.append(token_loss(base, targets).mean(1).cpu())
        for name, (head, router, _) in arms.items():
            logp = torch.stack([-token_loss(base + adapter(tail), targets).cpu() for adapter in head.adapters], dim=1)
            for k in (2, 3):
                record_scores(metrics, name, k, logp, router, features)

    cols = ("nll", "delta_nll", "top1_flip", "set_flip")
    def summarize(values):
        return dict(zip(cols, values.mean(dim=0).tolist()))

    comparison = {}
    for name, cases in metrics.items():
        flat = {key: torch.cat(values) for key, values in cases.items()}
        comparison[name] = {case: summarize(values) for case, values in flat.items()}
        comparison[name]["noise_mean"] = summarize(torch.stack([flat[key] for key in noise]).mean(dim=0))
    return dict(windows=len(rows), base_nll=float(torch.cat(base_nll).double().mean()), methods=comparison)


def main():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.76, 0)
    assets = (REFERENCE / "settings30.json", REFERENCE / "data30_gpt2-medium_T256.pt",
              MODEL / "model.safetensors")
    for path in (*assets, Path(run30.__file__)):
        if digest(path) != SHA[path.name]:
            raise ValueError(f"Unexpected digest: {path}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    data = torch.load(assets[1], mmap=True, weights_only=True)
    cfg = json.loads(assets[0].read_bytes())["A"]
    rows, selection, sources = fresh_sets(data, cfg, OUT / "input" / "external", tokenizer)
    print(f"fresh windows per domain: { {name: len(x) for name, x in rows.items()} }", flush=True)
    noise = encode_noise(tokenizer)
    model = frozen_model("cuda:0")
    names = ("traffic", "uniform", "half") if (OUT / "input" / "half").is_dir() else ("traffic", "uniform")
    arms = {name: load_arm(name, model) for name in names}
    sets = {}
    for name, windows in rows.items():
        sets[name] = score_set(model, arms, windows, noise)
        print(f"evaluated {name}: {len(windows)} windows", flush=True)

    dump(OUT / "comparison.json", dict(
        checkpoints={name: arm[2] for name, arm in arms.items()}, input_sha256=SHA,
        tokenizer_sha256=digest(MODEL / "tokenizer.json"),
        sequence_width=WIDTH, prefix_tokens=PREFIX, noise_tokens=NOISE_TOKENS,
        first_scored_token=17, exact_overlap_tokens=SHINGLE, selection=selection,
        external_sources=sources, perturbations={case: tokenizer.batch_decode(values) for case, values in noise.items()},
        model_context="clean in all conditions", sets=sets))
    print("frozen checkpoint noise comparison complete", flush=True)


if __name__ == "__main__":
    main()
