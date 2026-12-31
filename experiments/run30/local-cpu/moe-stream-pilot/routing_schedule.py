"""Compare prefix-NLL growth and a preset schedule under a shared capacity."""
import os
import hashlib
import json
from time import perf_counter

import torch

from pilot import (CACHE, CACHE_SHA, CALIBRATION, CAP, HERE, MODEL, MODEL_SHA,
                   PATIENCE, PHASES, PHASE_SIZE, PREFIX, RANK, SEEDS, fit, select,
                   verified_hash)
from routing_layers import QualityRouter, calibrate_quality, encode, returns, split_items

TOTAL_STEPS = len(PHASES) * PHASE_SIZE
DEADLINES = tuple(round(TOTAL_STEPS * slot / CAP) for slot in range(1, CAP))
ORDERS = {"original": (0, 1, 2, 3, 4), "reordered": (0, 3, 1, 2, 4)}


class BudgetedRouter(QualityRouter):
    """Use the same routing rule with either scheduled births or early NLL births."""

    def __init__(self, deadlines, threshold):
        super().__init__("growing", threshold)
        self.deadlines = deadlines
        self.step = 0
        self.birth_reasons = []

    def observe(self, prefix, chosen, experts):
        self.step += 1
        if self.threshold is not None:
            selected = super().observe(prefix, chosen, experts)
            if selected != chosen:
                self.birth_reasons.append("prefix_nll")
                return selected
        if self.expert_count == CAP or self.step < self.deadlines[self.expert_count - 1]:
            return chosen
        added = self.expert_count
        self.expert_count += 1
        self.hard_prefixes = 0
        self.birth_reasons.append("schedule" if self.threshold is None else "deadline")
        return added


def assert_reference_match(case, reference):
    assert case["births"] == reference["births"], (case["seed"], case["births"], reference["births"])
    for current, prior in zip(case["phases"], reference["phases"], strict=True):
        assert current["routes_before_update"] == {int(k): v for k, v in prior["routes_before_update"].items()}
        assert abs(current["prequential_nll"] - prior["prequential_nll"]) < 1e-6
    assert abs(case["final_mean_nll"] - reference["final_mean_nll"]) < 1e-6


def main():
    from transformers import AutoModelForCausalLM, __version__

    result_path = HERE / "routing-schedule-results.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    started = perf_counter()
    torch.set_num_threads(int(os.environ.get("CL_CPU_THREADS", "8")))
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    verified_hash(CACHE, CACHE_SHA)
    verified_hash(MODEL / "model.safetensors", MODEL_SHA)
    pilot_path = HERE / "results.json"
    previous_path = HERE / "routing-layers-results.json"
    pilot, previous = [json.loads(path.read_bytes()) for path in (pilot_path, previous_path)]
    assert pilot["cache_sha256"] == previous["cache_sha256"] == CACHE_SHA
    assert pilot["model_sha256"] == previous["model_sha256"] == MODEL_SHA
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.float32, attn_implementation="sdpa",
    ).eval().requires_grad_(False)
    assert model.device.type == "cpu" and model.config.n_layer == 24
    cache = torch.load(CACHE, weights_only=True, map_location="cpu", mmap=True)
    cases, feature_seconds, source = [], {}, {}
    for seed in SEEDS:
        tick = perf_counter()
        calibration, blocks, validation, selection = select(cache, seed)
        assert selection == pilot["source"][str(seed)]["indices"]
        source[seed] = selection
        _, prefixes, suffix = encode(model, torch.cat([calibration, *blocks, *validation.values()]))
        history = prefixes[:CALIBRATION]
        threshold = calibrate_quality(history)
        feed, evaluate = split_items(tuple(zip(prefixes, *suffix, strict=True)), validation)
        feature_seconds[seed] = perf_counter() - tick
        print(f"seed={seed} identical windows encoded in {feature_seconds[seed]:.1f}s", flush=True)
        reference = next(row for row in previous["cases"] if row["seed"] == seed
                         and row["routing"] == "prefix-nll" and row["mode"] == "growing")
        assert abs(threshold - reference["threshold"]) < 1e-6
        for order, indices in ORDERS.items():
            assert sorted(indices) == list(range(len(PHASES)))
            phase_labels = tuple(PHASES[index] for index in indices)
            stream = [feed[index] for index in indices]
            for arm, router in [
                ("scheduled", BudgetedRouter(DEADLINES, threshold=None)),
                ("nll-with-deadlines", BudgetedRouter(DEADLINES, threshold)),
                ("nll-only", QualityRouter("growing", threshold)),
            ]:
                print(f"seed={seed} {order} {arm}", flush=True)
                case = fit("growing", history, stream, evaluate, seed, router=router,
                           phase_labels=phase_labels)
                if order == "original" and arm == "nll-only":
                    assert_reference_match(case, reference)
                if arm != "nll-only":
                    assert case["phases"][-1]["experts"] == CAP
                    assert case["trainable_parameters"] == CAP * case["active_parameters"]
                    assert all(birth["step"] <= due for birth, due in zip(case["births"], DEADLINES, strict=True))
                reasons = router.birth_reasons if arm != "nll-only" else ["prefix_nll"] * len(case["births"])
                case["birth_reasons"] = reasons
                case["available_expert_steps"] = TOTAL_STEPS + sum(TOTAL_STEPS - b["step"] for b in case["births"])
                case["order"], case["arm"] = order, arm
                case["returns"] = returns(case)
                cases.append(case)
        del _, prefixes, suffix, history, feed, evaluate, stream
    payload = {
        "device": "cpu", "dtype": "float32", "torch": torch.__version__, "transformers": __version__,
        "model_sha256": MODEL_SHA, "cache_sha256": CACHE_SHA,
        "input_reports_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in (pilot_path, previous_path)},
        "source": source, "block_indices_zero_based": ORDERS, "phase_examples": PHASE_SIZE,
        "expert_cap": CAP, "rank_per_expert": RANK, "prefix_tokens": PREFIX,
        "growth_patience": PATIENCE, "scheduled_growth_steps": DEADLINES,
        "feature_seconds": feature_seconds, "wall_seconds": perf_counter() - started, "cases": cases,
    }
    stage = result_path.with_suffix(".tmp")
    stage.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    stage.replace(result_path)


if __name__ == "__main__":
    main()
