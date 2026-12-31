"""Compare six frozen-adapter routers on a common held-out suffix."""
import json
from pathlib import Path
from statistics import mean

import torch
from torch import nn
from torch.nn import functional as F

import replay_runtime as run30
from fixed_core import Centroids, DOMAINS, LoRAHead, owners_for, text_plan
from train import MODEL, OUT, REFERENCE, SHA, digest, dump, encode, frozen_model, token_loss

LENGTHS = (16, 32, 64)
EXTERNAL = ("web", "c4", "pile")
SUFFIX = max(LENGTHS)-1
SHINGLE = 32


def load_adapter(path, ranks, model):
    checkpoint = path/"last.pt"
    meta = json.loads((path/"complete.json").read_bytes())
    if meta["day"] != 38 or digest(checkpoint) != meta["checkpoint_sha256"]:
        raise ValueError(f"Unverified checkpoint: {path}")
    obj = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if obj["records"][-1]["day"] != 38 or obj["identity"]["inputs"] != SHA:
        raise ValueError(f"Checkpoint identity differs: {path}")
    head = LoRAHead(model.lm_head, ranks)
    head.adapters.load_state_dict(obj["adapters"])
    return head.eval().requires_grad_(False), obj["router"], meta["checkpoint_sha256"]


def train_stream(data, cfg, seed):
    windows, owners = [], []
    for day in range(1,39):
        rows = run30.night_windows(data, cfg, day)
        fit, _ = text_plan(len(rows), cfg["ref"], cfg["batch"], cfg["passes"], seed, day)
        windows.append(rows[fit])
        owners.append(owners_for(cfg["schedule_of"][day], len(rows))[fit])
    return torch.cat(windows), torch.cat(owners)


def shingles(row):
    # Use the same dtype for train and validation when comparing byte slices.
    row = row.to(torch.int32).contiguous().numpy()
    raw = row.tobytes()
    width = SHINGLE*row.itemsize
    for start in range(0, len(raw)-width+1, row.itemsize):
        yield raw[start:start+width]


def overlap_filter(train, validation):
    index = {}
    for domain, windows in validation.items():
        for i, row in enumerate(windows):
            for key in set(shingles(row)):
                index.setdefault(key, set()).add((domain, i))
    overlap = set()
    keep = []
    for i, row in enumerate(train):
        hits = set()
        for key in shingles(row):
            hits.update(index.get(key, ()))
        if hits:
            overlap.update(hits)
        else:
            keep.append(i)
    clean = {domain: torch.tensor([(domain, i) not in overlap for i in range(len(rows))])
             for domain, rows in validation.items()}
    return torch.tensor(keep, dtype=torch.long), clean


@torch.no_grad()
def training_features(model, rows):
    by_length = {n: [] for n in LENGTHS}
    for i, batch in enumerate(rows[:, :max(LENGTHS)].split(16)):
        hidden = model.transformer(batch.long().to(model.device), use_cache=False).last_hidden_state
        for n in LENGTHS:
            by_length[n].append(F.normalize(hidden[:, :n].mean(1), dim=-1).cpu())
        if (i+1) % 256 == 0:
            print(f"encoded {(i+1)*16}/{len(rows)} training prefixes", flush=True)
    return {n: torch.cat(parts) for n, parts in by_length.items()}


def classifiers(features, owners, model):
    device = model.device
    classifiers_by_length = {}
    weights = owners.bincount().float().reciprocal().to(device)
    targets = owners.to(device)
    for n, vectors in features.items():
        x = vectors.to(device)
        layer = nn.Linear(x.shape[1], len(DOMAINS), device=device)
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
        optimizer = torch.optim.LBFGS(layer.parameters(), max_iter=60, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(layer(x), targets, weight=weights) + .001*layer.weight.square().sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        classifiers_by_length[n] = layer.eval().requires_grad_(False)
    return classifiers_by_length


@torch.no_grad()
def score(model, val, fixed, single, original, centroids, classifiers_by_length):
    result = {}
    for domain, rows in val.items():
        methods = {}
        for batch in rows.split(4):
            hidden = encode(model, batch).to(model.device)
            target = batch[:, 1:].long().to(model.device)
            features = {n: F.normalize(hidden[:, :n].mean(1), dim=-1) for n in LENGTHS}
            owners = {"original16": original.choose(hidden[:, :16].mean(1).cpu())}
            for n in LENGTHS:
                owners[f"centroid{n}"] = centroids[n].choose(features[n].cpu())
                owners[f"linear{n}"] = classifiers_by_length[n](features[n]).cpu().argmax(1)
            base = model.lm_head(hidden)
            full_losses, losses = [], []
            for adapter in fixed.adapters:
                loss = token_loss(base + adapter(hidden), target)
                full_losses.append(loss.mean(1).cpu())
                losses.append(loss[:, SUFFIX:].mean(1).cpu())
            table = torch.stack(losses, dim=1)
            full_table = torch.stack(full_losses, dim=1)
            control = token_loss(base + single.adapters[0](hidden), target)
            methods.setdefault("single", []).extend(control[:, SUFFIX:].mean(1).cpu().tolist())
            methods.setdefault("single_full", []).extend(control.mean(1).cpu().tolist())
            if domain in DOMAINS:
                oracle = DOMAINS.index(domain)
                methods.setdefault("known", []).extend(table[:, oracle].tolist())
                methods.setdefault("known_full", []).extend(full_table[:, oracle].tolist())
            for key, route in owners.items():
                sample = methods.setdefault(key, dict(route=[], suffix=[], full=[]))
                sample["route"].extend(route.tolist())
                sample["suffix"].extend(table.gather(1, route[:,None]).flatten().tolist())
                sample["full"].extend(full_table.gather(1, route[:,None]).flatten().tolist())
        result[domain] = methods
        print(f"evaluated {domain}", flush=True)
    return result


def summarize(raw, clean=None):
    rows = {}
    for domain, methods in raw.items():
        chosen = list(range(len(methods["single"]))) if clean is None else clean[domain].nonzero().flatten().tolist()
        items = dict(windows=len(chosen))
        known = mean(methods["known"][i] for i in chosen) if domain in DOMAINS else None
        for key, values in methods.items():
            if isinstance(values, dict):
                record = dict(nll=mean(values["suffix"][i] for i in chosen),
                              ce=mean(values["full"][i] for i in chosen),
                              route_counts=[sum(values["route"][i]==owner for i in chosen)
                                            for owner in range(len(DOMAINS))])
                if known is not None:
                    record.update(regret=record["nll"]-known,
                                  accuracy=record["route_counts"][DOMAINS.index(domain)]/len(chosen))
                items[key] = record
            else:
                items[key] = mean(values[i] for i in chosen)
        rows[domain] = items
    return rows


def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.cuda.set_per_process_memory_fraction(.76, 0)
    assets = (REFERENCE/"settings30.json", REFERENCE/"data30_gpt2-medium_T256.pt",
              MODEL/"model.safetensors", Path(run30.__file__))
    for path in assets:
        if digest(path) != SHA[path.name]:
            raise ValueError(f"Unexpected digest: {path}")
    cfg = json.loads(assets[0].read_bytes())["A"]
    data = torch.load(assets[1], weights_only=True, mmap=True)
    model = frozen_model("cuda:0")
    fixed, saved_router, fixed_sha = load_adapter(OUT/"input/fixed", [4]*5, model)
    single, _, single_sha = load_adapter(OUT/"input/single", [20], model)
    original = Centroids(5, model.config.n_embd)
    original.load_state_dict(saved_router)
    train, owners = train_stream(data, cfg, seed=0)
    torch.testing.assert_close(owners.bincount(), original.count)
    val = {name: rows[:128] for name, rows in data["val"].items()}
    assert set(val)==set(DOMAINS+EXTERNAL) and all(len(rows)==128 for rows in val.values())
    keep, clean = overlap_filter(train, val)
    used = owners[keep]
    print(f"router fit kept {len(keep)}/{len(train)} windows", flush=True)
    features = training_features(model, train[keep])
    centers = {n: Centroids(5, model.config.n_embd) for n in LENGTHS}
    for n, vectors in features.items():
        centers[n].observe(vectors, used)
    fitted = classifiers(features, used, model)
    raw = score(model, val, fixed, single, original, centers, fitted)
    expected = [36,84,99,112,112]
    for domain, count in zip(DOMAINS, expected):
        assert raw[domain]["original16"]["route"].count(DOMAINS.index(domain)) == count, domain
    torch.save(dict(prefixes=LENGTHS, domains=DOMAINS, centroids={n: m.state_dict() for n,m in centers.items()},
                    classifiers={n: m.cpu().state_dict() for n,m in fitted.items()},
                    input_checkpoints=dict(single=single_sha, fixed=fixed_sha)), OUT/"router-candidates.pt")
    dump(OUT/"per-window.json", raw)
    dump(OUT/"comparison.json", dict(suffix_starts_at_token=65, prefixes=LENGTHS, trained=len(keep),
         train_counts=dict(zip(DOMAINS, used.bincount().tolist())),
         overlap_counts={d:int((~mask).sum()) for d, mask in clean.items()},
         source=dict(single=single_sha, fixed=fixed_sha), all_windows=summarize(raw),
         overlap_free_windows=summarize(raw, clean)))
    print("router comparison complete", flush=True)


if __name__ == "__main__":
    main()
