"""Compare inference routing methods while keeping the final Run 30 adapters frozen."""
import json
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

import replay_runtime as run30
from adaptive_router import features_with_bias, fit_expected_nll, mixture_logp, routing_weights
from fixed_core import DOMAINS, owners_for, text_plan
from route_probe import EXTERNAL, SUFFIX, load_adapter, overlap_filter, shingles, train_stream
from train import MODEL, OUT, REFERENCE, SHA, digest, dump, frozen_model, token_loss

PREFIX = 16
ROUTES = ("current", "prefix_nll", "predict_nll", "mix2")


def daily_reference(data, cfg):
    windows = {name: [] for name in DOMAINS}
    for day in range(1,39):
        rows = run30.night_windows(data, cfg, day)
        owners = owners_for(cfg["schedule_of"][day], len(rows))
        fit, _ = text_plan(len(rows), cfg["ref"], cfg["batch"], cfg["passes"], 0, day)
        unused = torch.ones(len(rows), dtype=torch.bool)
        unused[fit] = False
        for i, name in enumerate(DOMAINS):
            windows[name].extend(rows[unused & (owners==i)])
    return {"fresh_"+name: torch.stack(rows) for name, rows in windows.items()}


def split_data(train, owners, reference, archive):
    keep, masks = overlap_filter(train, dict(archive, **reference))
    _, fresh_vs_archive = overlap_filter(torch.cat(list(archive.values())), reference)
    rng = torch.Generator().manual_seed(20261205)
    fit, calibration = [], []
    for i in range(len(DOMAINS)):
        choices = keep[owners[keep]==i]
        choices = choices[torch.randperm(len(choices), generator=rng)]
        if len(choices) < 320:
            raise ValueError(f"Too few clean training windows for {DOMAINS[i]}")
        fit.extend(choices[:256].tolist())
        calibration.extend(choices[256:320].tolist())
    # Screen calibration against the actual router training subset, grouped by domain.
    cal = torch.tensor(calibration, dtype=torch.long)
    by_domain = {name: train[cal[owners[cal]==i]] for i, name in enumerate(DOMAINS)}
    _, cal_masks = overlap_filter(train[fit], by_domain)
    cal = torch.cat([cal[owners[cal]==i][cal_masks[name]] for i, name in enumerate(DOMAINS)])
    if len(owners[cal].unique()) != len(DOMAINS):
        raise ValueError("Calibration must contain all five domains")
    fresh = {}
    seen = set()
    for name, rows in reference.items():
        chosen = []
        for i in (masks[name] & fresh_vs_archive[name]).nonzero().flatten().tolist():
            keys = set(shingles(rows[i]))
            if keys.isdisjoint(seen):
                chosen.append(rows[i])
                seen.update(keys)
        if not chosen:
            raise ValueError(f"No independent reference windows for {name}")
        fresh[name.removeprefix("fresh_")] = torch.stack(chosen)
    return torch.tensor(fit), cal, fresh, {name: masks[name] for name in archive}


@torch.no_grad()
def score(model, fixed, single, rows, *, start=SUFFIX):
    prefixes, prefix_costs, candidate_lp, control, base_prefix = [], [], [], [], []
    device = model.device
    for part in rows.split(4):
        ids = part.to(device, dtype=torch.long)
        h = model.transformer(ids[:, :-1], use_cache=False).last_hidden_state
        prefixes.append(F.normalize(h[:, :PREFIX].mean(1), dim=-1).cpu())
        base = model.lm_head(h)
        base_prefix.append(-token_loss(base[:, :PREFIX-1], ids[:, 1:PREFIX]).cpu())
        costs, suffix = [], []
        for adapter in fixed.adapters:
            nll = token_loss(base + adapter(h), ids[:, 1:])
            costs.append(nll[:, :PREFIX-1].mean(1).cpu())
            suffix.append(-nll[:, start:].cpu())
        prefix_costs.append(torch.stack(costs, dim=1))
        candidate_lp.append(torch.stack(suffix, dim=1))
        nll = token_loss(base + single.adapters[0](h), ids[:, 1:])
        control.append(nll[:, start:].mean(1).cpu())
    return tuple(torch.cat(parts) for parts in (prefixes, prefix_costs, candidate_lp, control, base_prefix))


def candidate_losses(logp):
    return -logp.mean(-1)


def select(values, owners):
    return values.gather(1, owners[:, None]).flatten()


def mix_two(logp, expected, temperature):
    ranking, log_weights = routing_weights(expected, 2, temperature)
    return -mixture_logp(logp, ranking, log_weights).mean(dim=1), ranking


def tune(fit_data, cal_data, labels):
    fit_x, _, fit_lp, _, _ = fit_data
    cal_x, _, cal_lp, _, _ = cal_data
    fit_loss, cal_loss = candidate_losses(fit_lp), candidate_losses(cal_lp)
    balanced = labels.bincount().float().reciprocal()[labels].double()
    balanced /= balanced.sum()
    penalties = (0.0001,0.001,0.01,0.1)
    temps = (0.03,0.07,0.15,0.35,1.0)
    candidates = []
    for penalty in penalties:
        weights = fit_expected_nll(fit_x, fit_loss, penalty)
        predicted = features_with_bias(cal_x)@weights
        nll = select(cal_loss, predicted.argmin(1))
        candidates.append((float(nll@balanced.to(nll)), penalty, weights, predicted))
    _, penalty, weights, predicted = min(candidates, key=lambda row: row[0])
    temperature = min(temps, key=lambda t: float(mix_two(cal_lp,predicted,t)[0]@balanced))
    return penalty, temperature, weights


def evaluate(domain, bundle, current, expected_weights, temperature, mask=None, *, causal=False):
    if mask is not None:
        bundle = tuple(x[mask] for x in bundle)
    features, prefix_costs, logp, control, base_prefix = bundle
    expected = features_with_bias(features)@expected_weights
    losses = candidate_losses(logp)
    routed_lp = logp
    if causal:
        shared_prefix = base_prefix[:, None].expand(-1, logp.shape[1], -1)
        routed_lp = torch.cat((shared_prefix, logp[:, :, PREFIX-1:]), dim=-1)
    routed_losses = candidate_losses(routed_lp) if causal else losses
    routes = {
        "current": F.linear(features, current["weight"], current["bias"]).argmax(1),
        "prefix_nll": prefix_costs.argmin(1),
        "predict_nll": expected.argmin(1),
    }
    methods = {}
    for key, route in routes.items():
        row = dict(nll=float(select(routed_losses, route).double().mean()), counts=route.bincount(minlength=5).tolist())
        if domain in DOMAINS:
            row["correct_top1"] = int((route==DOMAINS.index(domain)).sum())
        methods[key] = row
    for k in (2, 3):
        ranked, log_weights = routing_weights(expected, k, temperature)
        route = ranked[:, 0]
        nll = -mixture_logp(routed_lp, ranked, log_weights).mean(dim=1)
        row = dict(nll=float(nll.double().mean()), counts=route.bincount(minlength=5).tolist())
        if domain in DOMAINS:
            idx = DOMAINS.index(domain)
            row["correct_top1"] = int((route==idx).sum())
            row["contains_known"] = int((ranked==idx).any(dim=1).sum())
        methods[f"mix{k}"] = row
    methods["single"] = dict(nll=float(control.double().mean()))
    methods["best_single_expert"] = dict(nll=float(losses.min(1).values.double().mean()))
    if domain in DOMAINS:
        methods["known"] = dict(nll=float(losses[:, DOMAINS.index(domain)].double().mean()))
    return dict(windows=len(features), methods=methods)


def full_window(model, fixed, single, data, source, current, previous, cost_input):
    router_path = cost_input/"cost-router.pt"
    saved = torch.load(router_path, weights_only=True, map_location="cpu")
    old = json.loads((cost_input/"comparison.json").read_bytes())
    previous_sha = digest(previous)
    if (saved["input_checkpoints"] != source or old["source"] != source
            or tuple(saved["domains"]) != DOMAINS or saved["prefix"] != PREFIX
            or old["previous_router_sha256"] != previous_sha
            or old["ridge"] != saved["penalty"] or old["mixture_temperature"] != saved["temperature"]):
        raise ValueError("Saved routers and metrics must refer to the same probe and adapters")

    history_ce = dict(web=3.467097043991089, code=1.7555001974105835, german=2.8835973739624023,
                      dutch=3.5342273712158203, pubmed=2.9436774253845215, french=3.426370143890381,
                      c4=3.460376739501953, pile=3.156787633895874)

    retrospective, causal = {}, {}
    archive = old["sets"]["archive"]
    weights, temperature = saved["weights"], saved["temperature"]
    for domain in DOMAINS+EXTERNAL:
        windows = data["val"][domain]
        if tuple(windows.shape) != (archive[domain]["windows"], 257):
            raise ValueError(f"Different historical windows for {domain}")
        bundle = score(model, fixed, single, windows, start=0)
        retrospective[domain] = evaluate(domain, bundle, current, weights, temperature)
        causal[domain] = evaluate(domain, bundle, current, weights, temperature, causal=True)
        for key in ROUTES:
            before = archive[domain]["methods"][key]
            after = retrospective[domain]["methods"][key]
            if any(before.get(field) != after.get(field)
                   for field in ("counts", "correct_top1", "contains_known")):
                raise ValueError(f"Routing changed: {domain}/{key}")
        historical = dict(nll=history_ce[domain])
        for table in (retrospective, causal):
            table[domain]["methods"]["original_run30"] = historical
        print(f"evaluated full window {domain}", flush=True)

    sets = dict(archive=retrospective, archive_causal=causal)
    if Path("/audit/manifest.json").is_file():
        from windows import benchmark
        sets["fresh_causal"] = {}
        for domain, windows in benchmark():
            bundle = score(model, fixed, single, windows, start=0)
            sets["fresh_causal"][domain] = evaluate(domain, bundle, current, weights, temperature, causal=True)
            print(f"evaluated full fresh window {domain}", flush=True)

    dump(OUT/"comparison.json", dict(
        source=source, previous_router_sha256=previous_sha, cost_router_sha256=digest(router_path),
        history=dict(arm="finetune_free", seed=0, day=38,
                     val_cache_sha256=SHA["data30_gpt2-medium_T256.pt"]),
        prefix=PREFIX, first_scored_token=2, last_scored_token=257,
        sets=sets))
    print("full-window routing comparison complete", flush=True)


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
    previous = OUT/"input/previous/router-candidates.pt"
    previous_data = torch.load(previous, weights_only=True, map_location="cpu")
    source = dict(single=single_sha, fixed=fixed_sha)
    if previous_data["input_checkpoints"] != source or tuple(previous_data["domains"]) != DOMAINS:
        raise ValueError("Previous classifier uses different adapters or domains")
    current = previous_data["classifiers"][16]
    cost_input = OUT/"input/cost"
    if cost_input.is_dir():
        full_window(model, fixed, single, data, source, current, previous, cost_input)
        return
    train, owners = train_stream(data, cfg, seed=0)
    torch.testing.assert_close(owners.bincount(), saved_router["count"])
    archive = {name: data["val"][name][:128] for name in DOMAINS+EXTERNAL}
    fit, cal, fresh, archive_clean = split_data(train, owners, daily_reference(data,cfg), archive)
    benchmark_id = "daily-reference"
    if Path("/audit/manifest.json").is_file():
        from windows import benchmark
        fresh = dict(benchmark())
        benchmark_id = "run30-fresh-v1"
    print(f"router fit={len(fit)} calibration={len(cal)} fresh={sum(map(len,fresh.values()))}", flush=True)
    fit_data = score(model, fixed, single, train[fit])
    print("scored router training set", flush=True)
    cal_data = score(model, fixed, single, train[cal])
    penalty, temperature, weights = tune(fit_data, cal_data, owners[cal])
    print(f"selected ridge={penalty} mixture temperature={temperature}", flush=True)
    rows = dict(archive={}, archive_overlap_free={}, fresh={})
    for domain, windows in archive.items():
        bundle = score(model, fixed, single, windows)
        rows["archive"][domain] = evaluate(domain,bundle,current,weights,temperature)
        rows["archive_overlap_free"][domain] = evaluate(domain,bundle,current,weights,temperature,archive_clean[domain])
        print(f"evaluated archive {domain}", flush=True)
    reference = (89,97,101,121,103)
    for name, target in zip(DOMAINS,reference):
        assert rows["archive"][name]["methods"]["current"]["correct_top1"]==target, name
    for domain, windows in fresh.items():
        rows["fresh"][domain] = evaluate(domain,score(model,fixed,single,windows),current,weights,temperature)
        print(f"evaluated fresh {domain}", flush=True)
    torch.save(dict(weights=weights,temperature=temperature,penalty=penalty,domains=DOMAINS,prefix=PREFIX,
                    input_checkpoints=source),OUT/"cost-router.pt")
    dump(OUT/"comparison.json",dict(source=source,previous_router_sha256=digest(previous),prefix=PREFIX,
         suffix_starts_at_token=65,fit_by_domain=dict(zip(DOMAINS,owners[fit].bincount().tolist())),
         calib_by_domain=dict(zip(DOMAINS,owners[cal].bincount().tolist())),
         ridge=penalty,mixture_temperature=temperature,fresh_benchmark=benchmark_id,sets=rows))
    print("cost routing comparison complete", flush=True)


if __name__ == "__main__":
    main()
