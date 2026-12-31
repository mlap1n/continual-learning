"""Compare layer-based and observed-prefix NLL routing on the same Run 30 stream."""
import os
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
from torch.nn import functional as F

from pilot import (CACHE, CACHE_SHA, CALIBRATION, CAP, EVAL_SIZE, HERE, LENGTH,
                   MODEL, MODEL_SHA, PATIENCE, PHASES, PHASE_SIZE, PREDICTIONS,
                   PREFIX, SEEDS, fit, select, unit, verified_hash)

LAYERS = (2, 6, 12, 24)
MODES = ("fixed", "growing")
QUALITY_MARGIN = 0.1


class QualityRouter:
    """Use next-token NLL on the observed prefix for selection and growth."""

    def __init__(self, mode, threshold):
        self.mode = mode
        self.threshold = threshold
        self.expert_count = CAP if mode == "fixed" else 1
        self.hard_prefixes = 0

    @staticmethod
    @torch.no_grad()
    def score(prefix, expert):
        features, base, tokens = prefix
        return F.cross_entropy(base + expert(features), tokens).item()

    def choose(self, prefix, experts):
        return min(range(len(experts)), key=lambda index: self.score(prefix, experts[index]))

    def observe(self, prefix, chosen, experts):
        if self.mode != "growing" or self.expert_count == CAP:
            return chosen
        if self.score(prefix, experts[chosen]) <= self.threshold:
            self.hard_prefixes = 0
            return chosen
        self.hard_prefixes += 1
        if self.hard_prefixes < PATIENCE:
            return chosen
        added = self.expert_count
        self.expert_count += 1
        self.hard_prefixes = 0
        return added


@torch.no_grad()
def encode(model, rows):
    points = {layer: [] for layer in LAYERS}
    suffix_features, suffix_logits, prefix_features, prefix_logits = [], [], [], []
    for batch in rows[:, :LENGTH].split(8):
        output = model.transformer(batch[:, :-1], use_cache=False, output_hidden_states=True)
        final = output.last_hidden_state
        for layer in LAYERS:
            points[layer].append(unit(output.hidden_states[layer][:, :PREFIX].mean(dim=1)))
        suffix = final[:, list(PREDICTIONS)].contiguous()
        prefix = final[:, :PREFIX-1].contiguous()
        suffix_features.append(suffix)
        suffix_logits.append(model.lm_head(suffix))
        prefix_features.append(prefix)
        prefix_logits.append(model.lm_head(prefix))
    targets = rows[:, [position+1 for position in PREDICTIONS]]
    prefixes = tuple(zip(torch.cat(prefix_features), torch.cat(prefix_logits), rows[:, 1:PREFIX], strict=True))
    return {layer: torch.cat(parts) for layer, parts in points.items()}, prefixes, (
        torch.cat(suffix_features), torch.cat(suffix_logits), targets)


def calibrate_quality(prefixes):
    base_losses = torch.tensor([F.cross_entropy(base, tokens).item() for _, base, tokens in prefixes])
    return torch.quantile(base_losses, 0.95).item() + QUALITY_MARGIN


def split_items(items, names):
    stop = CALIBRATION + len(PHASES) * PHASE_SIZE
    stream = [items[i:i+PHASE_SIZE] for i in range(CALIBRATION, stop, PHASE_SIZE)]
    validation = {name: items[stop+i*EVAL_SIZE:stop+(i+1)*EVAL_SIZE] for i, name in enumerate(names)}
    return stream, validation


def returns(case):
    phases = case["phases"]
    findings = {}
    occurrences = {}
    for index, phase in enumerate(phases):
        occurrences.setdefault(phase["domain"], []).append(index)
    for domain, indices in occurrences.items():
        if len(indices) < 2:
            continue
        first, again = indices[:2]
        trained = phases[first]["updated"]
        expert = max(trained, key=trained.get)
        routes = phases[again]["routes_before_update"]
        first_eval = phases[first]["held_out"][domain]
        before_return = phases[again-1]["held_out"][domain]
        after_return = phases[again]["held_out"][domain]
        findings[domain] = {
            "expert": expert, "first_training_windows": trained[expert],
            "return_route_windows": routes.get(expert, 0), "return_windows": PHASE_SIZE,
            "nll_after_first_block": first_eval["nll"], "nll_before_return": before_return["nll"],
            "nll_after_return": after_return["nll"],
        }
    return findings


def main():
    from transformers import AutoModelForCausalLM, __version__

    result_path = HERE / "routing-layers-results.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    started = perf_counter()
    torch.set_num_threads(int(os.environ.get("CL_CPU_THREADS", "8")))
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    verified_hash(CACHE, CACHE_SHA)
    verified_hash(MODEL / "model.safetensors", MODEL_SHA)
    baseline_path = HERE / "results.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.float32, attn_implementation="sdpa",
    ).eval().requires_grad_(False)
    assert model.device.type == "cpu" and model.config.n_layer == 24
    cache = torch.load(CACHE, weights_only=True, map_location="cpu", mmap=True)
    cases, feature_times = [], {}
    for seed in SEEDS:
        tick = perf_counter()
        cal, stream, val, selection = select(cache, seed)
        assert selection == baseline["source"][str(seed)]["indices"]
        if seed == SEEDS[0]:
            pair = cal[0].repeat(2, 1)
            pair[1, PREFIX:] = cal[1, PREFIX:]
            assert not torch.equal(pair[0, PREFIX:], pair[1, PREFIX:])
            geo, quality, _ = encode(model, pair)
            for value in geo.values():
                torch.testing.assert_close(value[0], value[1], atol=1e-6, rtol=1e-6)
            for a, b in zip(quality[0], quality[1], strict=True):
                torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)

        geometry, prefixes, suffix = encode(model, torch.cat([cal, *stream, *val.values()]))
        feature_times[seed] = perf_counter() - tick
        print(f"seed={seed} input windows verified and features ready ({feature_times[seed]:.1f}s)", flush=True)
        threshold = calibrate_quality(prefixes[:CALIBRATION])
        for kind, points in [*((f"layer-{layer}", geometry[layer]) for layer in LAYERS),
                             ("prefix-nll", prefixes)]:
            feed, evaluate = split_items(tuple(zip(points, *suffix, strict=True)), val)
            for mode in MODES:
                print(f"{kind} {mode}", flush=True)
                router = QualityRouter(mode, threshold) if kind == "prefix-nll" else None
                result = fit(mode, points[:CALIBRATION], feed, evaluate, seed, router=router)
                result["routing"] = kind
                result["returns"] = returns(result)
                if kind == "layer-24":
                    old = next(row for row in baseline["cases"] if row["seed"] == seed and row["mode"] == mode)
                    for before, after in zip(old["phases"], result["phases"], strict=True):
                        archived_routes = {int(expert): count for expert, count in before["routes_before_update"].items()}
                        assert archived_routes == after["routes_before_update"]
                        assert abs(before["prequential_nll"] - after["prequential_nll"]) < 1e-6
                    assert old["births"] == result["births"]
                cases.append(result)
        del geometry, prefixes, suffix, points, feed, evaluate
    payload = {
        "device": "cpu", "dtype": "float32", "torch": torch.__version__, "transformers": __version__,
        "cache_sha256": CACHE_SHA, "model_sha256": MODEL_SHA,
        "baseline_sha256": hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
        "phase_labels_for_evaluation_only": list(PHASES), "phase_examples": PHASE_SIZE,
        "prefix_tokens": PREFIX, "quality_prediction_count": PREFIX-1,
        "quality_calibration_quantile": 0.95, "quality_margin_nats": QUALITY_MARGIN,
        "quality_growth_patience": PATIENCE, "feature_seconds": feature_times,
        "wall_seconds": perf_counter() - started, "cases": cases,
    }
    stage = result_path.with_suffix(".tmp")
    stage.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    stage.replace(result_path)


if __name__ == "__main__":
    main()
