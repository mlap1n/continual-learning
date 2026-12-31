"""Replay the original routing decisions and inspect novelty detection without weight updates."""

import os
import json
from pathlib import Path
from statistics import mean

import torch
from transformers import AutoModelForCausalLM

from pilot import (CACHE, CACHE_SHA, CALIBRATION, CAP, DOMAINS, HERE, LENGTH, MODEL, MODEL_SHA,
                   PATIENCE, PHASES, PHASE_SIZE, PREFIX, Router, unit, verified_hash)


@torch.no_grad()
def encode_prefix(model, rows):
    return torch.cat([
        unit(model.transformer(batch[:, :-1], use_cache=False).last_hidden_state[:, :PREFIX].mean(1))
        for batch in rows[:, :LENGTH].split(8)
    ])


def replay(history, features, threshold):
    router = Router("growing", history, CAP, threshold, PATIENCE)
    births, phases = [], []
    for phase, section in enumerate(features.split(PHASE_SIZE)):
        distances, candidates = [], []
        for index, point in enumerate(section):
            chosen = router.choose(point)
            distances.append(1 - (router.centers[chosen] @ point).item())
            before = len(router.centers)
            updating = router.observe(point, chosen)
            candidates.append(len(router.pending))
            if len(router.centers) != before:
                births.append({"step": phase * PHASE_SIZE + index + 1, "expert": updating, "phase": phase + 1})
        phases.append({"phase": phase + 1, "domain": PHASES[phase], "max_distance": max(distances),
                       "mean_distance": mean(distances), "above_threshold": sum(x > threshold for x in distances),
                       "max_pending": max(candidates)})
    return {"threshold": threshold, "births": births, "phases": phases}


def main():
    torch.set_num_threads(int(os.environ.get("CL_CPU_THREADS", "8")))
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    verified_hash(CACHE, CACHE_SHA)
    verified_hash(MODEL / "model.safetensors", MODEL_SHA)
    main_result = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    data = torch.load(CACHE, weights_only=True, map_location="cpu", mmap=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.float32, attn_implementation="sdpa",
    ).eval()
    results = {}
    for case in (c for c in main_result["cases"] if c["mode"] == "growing"):
        seed = case["seed"]
        source = main_result["source"][str(seed)]["indices"]
        cal = data["train"][PHASES[0]][source["calibration"]]
        train = [data["train"][name][rows] for name, rows in zip(PHASES, source["training"], strict=True)]
        val = [data["val"][name][source["validation"][name]] for name in DOMAINS]
        # Match batch shapes used in the experiment, including the tail.
        codes = encode_prefix(model, torch.cat([cal, *train, *val]))
        history, features = codes[:CALIBRATION], codes[CALIBRATION:CALIBRATION + len(PHASES) * PHASE_SIZE]
        original = replay(history, features, case["threshold"])
        assert original["births"] == case["births"]
        distances = 1 - history @ unit(history.mean(0))
        exploratory = {f"q{int(q*100)}_without_margin": replay(history, features, torch.quantile(distances, q).item())
                       for q in (0.95, 0.75)}
        results[seed] = {"original": original, "exploratory_routing_only": exploratory}
        print(seed, json.dumps(results[seed]), flush=True)
    (HERE / "novelty-diagnostic.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()