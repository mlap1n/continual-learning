"""CPU replay comparison on the CL-08 paired Run 30 streams."""
import os
import hashlib
import json
from random import Random
from statistics import mean
from time import perf_counter

import torch

from pilot import (CACHE, CACHE_SHA, CAP, HERE, LENGTH, LR, MODEL, MODEL_SHA, PHASES,
                   PHASE_SIZE, PREDICTIONS, PREFIX, RANK, SEEDS, Expert, encode, loss,
                   select, shingles, verified_hash)
from routing_schedule import ORDERS

EVERY = 8
BUFFER_SIZE = 32
TOP_K = 40
GENERATION_BATCH = 8
ARMS = ("repeat-current", "real-replay", "synthetic-replay")


def replay_sources(stream_size, seed):
    """Match the two replay arms with a reservoir over previously seen indices."""
    rng = Random(seed)
    reservoir, sources = [], {}
    for index in range(stream_size):
        step = index + 1
        if step % EVERY == 0:
            sources[step] = rng.choice(reservoir)
        if len(reservoir) < BUFFER_SIZE:
            reservoir.append(index)
        else:
            slot = rng.randrange(step)
            if slot < BUFFER_SIZE:
                reservoir[slot] = index
    return sources


def proposal(arm, real, synthetic, current, source):
    if arm == "repeat-current":
        return real[current]
    if arm == "real-replay":
        return real[source]
    return synthetic[source]


def check_generated(prefixes, windows, validation):
    if windows.shape != (len(prefixes), LENGTH) or not torch.equal(windows[:, :PREFIX], prefixes):
        raise ValueError("Generated windows must preserve the prefix and window length")
    held_out = set().union(*(shingles(row) for row in validation))
    if any(not held_out.isdisjoint(shingles(row)) for row in windows):
        raise ValueError("Generated windows overlap the holdout at 32 tokens")


@torch.no_grad()
def generate(model, prefixes, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        completions = []
        for batch in prefixes.split(GENERATION_BATCH):
            completions.append(model.generate(
                batch, max_new_tokens=LENGTH-PREFIX, min_new_tokens=LENGTH-PREFIX,
                do_sample=True, top_k=TOP_K, temperature=1.0, use_cache=True,
                pad_token_id=model.config.eos_token_id,
            ))
        return torch.cat(completions)


@torch.no_grad()
def evaluate(expert, validation):
    return {domain: mean(loss(expert, row).item() for row in rows)
            for domain, rows in validation.items()}


def retention(phases):
    occurrences = {}
    for index, phase in enumerate(phases):
        occurrences.setdefault(phase["domain"], []).append(index)
    return {domain: {
                "after_first_nll": phases[first]["held_out"][domain],
                "before_return_nll": phases[again-1]["held_out"][domain],
                "after_return_nll": phases[again]["held_out"][domain],
            }
            for domain, indices in occurrences.items() if len(indices) == 2
            for first, again in [indices]}


def fit_replay(arm, real, synthetic, validation, labels, sources, seed):
    torch.manual_seed(seed + 1049)
    expert = Expert(real[0][1].shape[-1], real[0][2].shape[-1], CAP * RANK)
    optimizer = torch.optim.AdamW(expert.parameters(), lr=LR, weight_decay=0.0)
    phases, online_seconds, steps = [], 0.0, 0
    initial = evaluate(expert, validation)

    def update(row):
        value = loss(expert, row)
        if not torch.isfinite(value):
            raise ValueError("Nonfinite replay loss")
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        optimizer.step()
        return value.item()

    for index, row in enumerate(real):
        step = index + 1
        if index % PHASE_SIZE == 0:
            seen_nll, extra_nll = [], []
        tick = perf_counter()
        seen_nll.append(update(row))
        steps += 1
        if step in sources:
            extra_nll.append(update(proposal(arm, real, synthetic, index, sources[step])))
            steps += 1
        online_seconds += perf_counter() - tick
        if step % PHASE_SIZE == 0:
            phase = step // PHASE_SIZE
            phases.append({
                "phase": phase, "domain": labels[phase-1], "prequential_nll": mean(seen_nll),
                "extra_nll": mean(extra_nll), "extra_updates": len(extra_nll),
                "held_out": evaluate(expert, validation),
            })
    assert steps == len(real) + len(sources)
    assert sum(p["extra_updates"] for p in phases) == len(sources)
    return {
        "arm": arm, "seed": seed, "initial_held_out": initial, "phases": phases,
        "prequential_nll": mean(p["prequential_nll"] for p in phases),
        "final_nll": mean(phases[-1]["held_out"].values()), "retention": retention(phases),
        "current_updates": len(real), "extra_updates": len(sources), "total_updates": steps,
        "target_tokens": steps * len(PREDICTIONS), "online_seconds": online_seconds,
        "trainable_parameters": sum(p.numel() for p in expert.parameters()),
    }


def main():
    from transformers import AutoModelForCausalLM, __version__

    result_path = HERE / "replay-results.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    started = perf_counter()
    torch.set_num_threads(int(os.environ.get("CL_CPU_THREADS", "8")))
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    verified_hash(CACHE, CACHE_SHA)
    verified_hash(MODEL / "model.safetensors", MODEL_SHA)
    reference_path = HERE / "routing-schedule-results.json"
    reference = json.loads(reference_path.read_bytes())
    assert reference["block_indices_zero_based"] == {key: list(order) for key, order in ORDERS.items()}
    assert reference["cache_sha256"] == CACHE_SHA and reference["model_sha256"] == MODEL_SHA
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.float32, attn_implementation="sdpa",
    ).eval().requires_grad_(False)
    assert model.device.type == "cpu" and model.config.n_layer == 24
    cache = torch.load(CACHE, weights_only=True, map_location="cpu", mmap=True)
    cases, preparation, sources_by_order = [], {}, {}
    for seed in SEEDS:
        _, blocks, validation_rows, selection = select(cache, seed)
        assert selection == reference["source"][str(seed)]
        stream_rows = torch.cat(blocks)
        held_out_rows = torch.cat(list(validation_rows.values()))
        total = len(stream_rows)
        sources = replay_sources(total, seed + 3000)
        source_positions = sorted(set(sources.values()))
        reindex = {name: [base*PHASE_SIZE + offset for base in order for offset in range(PHASE_SIZE)]
                   for name, order in ORDERS.items()}
        synthetic_ids = sorted({order[pos] for order in reindex.values() for pos in source_positions})
        prompts = stream_rows[synthetic_ids, :PREFIX]
        tick = perf_counter()
        print(f"seed={seed} generating {len(prompts)} matched prefixes", flush=True)
        generated = generate(model, prompts, seed + 4000)
        generation_seconds = perf_counter() - tick
        print(f"seed={seed} generated in {generation_seconds:.2f}s; encoding", flush=True)
        check_generated(prompts, generated, held_out_rows)
        tick = perf_counter()
        frozen = encode(model, torch.cat([stream_rows[:, :LENGTH], held_out_rows[:, :LENGTH], generated]))
        source_end = total + len(held_out_rows)
        synthetic_features = dict(zip(synthetic_ids, frozen[source_end:], strict=True))
        offset, validation = total, {}
        for domain, rows in validation_rows.items():
            validation[domain] = frozen[offset:offset+len(rows)]
            offset += len(rows)
        preparation[seed] = {
            "source_ids_in_original_order": synthetic_ids, "generated_tokens": len(generated) * (LENGTH-PREFIX),
            "generation_seconds": generation_seconds, "feature_seconds": perf_counter() - tick,
            "generated_sha256": hashlib.sha256(generated.numpy().tobytes()).hexdigest(),
            "exact_real_continuations": (generated == stream_rows[synthetic_ids, :LENGTH]).all(dim=1).sum().item(),
        }
        sources_by_order[seed] = {}
        for order_name, order in reindex.items():
            labels = tuple(PHASES[index] for index in ORDERS[order_name])
            real = [frozen[index] for index in order]
            synthetic = {pos: synthetic_features[order[pos]] for pos in source_positions}
            sources_by_order[seed][order_name] = [
                {"step": step, "source_step": source+1, "original_index": order[source],
                 "source_domain": labels[source//PHASE_SIZE]} for step, source in sources.items()
            ]
            for arm in ARMS:
                case = fit_replay(arm, real, synthetic, validation, labels, sources, seed)
                case["order"] = order_name
                cases.append(case)
                print(f"seed={seed} {order_name} {arm} final={case['final_nll']:.5f}", flush=True)
        del frozen, synthetic_features, validation, real, synthetic
    payload = {
        "device": "cpu", "dtype": "float32", "torch": torch.__version__, "transformers": __version__,
        "model_sha256": MODEL_SHA, "cache_sha256": CACHE_SHA,
        "source_report_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        "orders": ORDERS, "source": reference["source"], "rank": CAP * RANK,
        "reservoir_capacity": BUFFER_SIZE, "extra_update_period": EVERY,
        "generator": {"teacher": "frozen GPT-2 Medium", "prefix_tokens": PREFIX, "top_k": TOP_K,
                      "temperature": 1.0, "synthetic_tokens_per_window": LENGTH-PREFIX},
        "preparation": preparation, "replay_sources": sources_by_order,
        "wall_seconds": perf_counter() - started, "cases": cases,
    }
    stage = result_path.with_suffix(".tmp")
    stage.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    stage.replace(result_path)


if __name__ == "__main__":
    main()
