"""Compare the measured Run 30/31 one-day plan with the captured swift-training planner."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent
sys.path[:0] = [str(HERE / "swift-source"), str(REFERENCE / "swift-training/tools")]

from continual_run30 import CACHE, DIGESTS, REFERENCE_FILES, read_json, sha256 as digest_file, verified_source, write_json
from continual_schedule import Settings, plan_day

DAY = 1


def hash_rows(values):
    encoded = json.dumps(values, separators=(",", ":")).encode("utf-8")
    return sha256(encoded).hexdigest()


def chunks(rows, size):
    return [list(rows[start:start + size]) for start in range(0, len(rows), size)]


def colab_plan(arm, seed, settings):
    is_once = arm == "day_whole_morning_evening_once"
    has_dreams = arm != "finetune_nodream"
    shared = torch.Generator().manual_seed(1_000_003 * (seed + 1) + 7919 * DAY)
    split = torch.randperm(settings["day"], generator=shared).tolist()
    held, train = split[:settings["ref"]], split[settings["ref"]:]
    dataset_size, batch_size = len(train), settings["batch"]
    day_passes = settings["passes"]

    if is_once:
        direct = chunks(train, batch_size)
        pass_rng = torch.Generator().manual_seed(9_000_011 * (seed + 1) + 7919 * DAY)
        dream_rng = torch.Generator().manual_seed(5_000_011 * (seed + 1) + 7919 * DAY)
    else:
        direct = []
        pass_rng = dream_rng = shared

    interleaved, text = [], list(direct)
    pool_size = settings["pool"]

    def take_dream():
        return torch.randperm(pool_size, generator=dream_rng)[:batch_size].tolist()

    if is_once:
        interleaved.extend(take_dream() for _ in direct)
    for _ in range(day_passes - int(is_once)):
        permutation = torch.randperm(dataset_size, generator=pass_rng).tolist()
        for batch in chunks([train[i] for i in permutation], batch_size):
            text.append(batch)
            if has_dreams:
                interleaved.append(take_dream())
    tail = [take_dream() for _ in range(settings["rem"])] if has_dreams else []
    return {"held": held, "train": train, "text": text, "dream": interleaved + tail,
            "day_text_steps": len(direct), "interleaved_dream_steps": len(interleaved)}


def native_plan(arm, seed, options):
    plan = plan_day(arm, seed=seed, day=DAY, settings=options)
    return {"held": list(plan.held_out), "train": list(plan.train),
            "text": [list(event.indices) for event in plan.events if event.kind == "text"],
            "dream": [list(event.indices) for event in plan.events if event.kind == "dream"],
            "day_text_steps": sum(event.kind == "text" and event.phase == "day" for event in plan.events),
            "interleaved_dream_steps": sum(event.kind == "dream" and event.phase != "block" for event in plan.events),
            "probes": [{"label": event.label, "arrival": event.arrival}
                       for event in plan.events if event.kind == "probe"]}


def pair_metrics(left, right, actual_rows):
    a, b = left["text"], right["text"]
    text_old, text_new = ([[actual_rows[i] for i in row] for row in batches] for batches in (a,b))
    return {
        "same_held_indices": len(set(left["held"]) & set(right["held"])),
        "same_train_indices": len(set(left["train"]) & set(right["train"])),
        "exact_aligned_batches": sum(x == y for x, y in zip(text_old, text_new, strict=True)),
        "same_aligned_batch_members": sum(set(x) == set(y) for x, y in zip(a,b,strict=True)),
        "same_aligned_window_positions": sum(x == y for p,q in zip(a,b,strict=True) for x,y in zip(p,q,strict=True)),
        "colab_text_sha256": hash_rows(a), "swift_text_sha256": hash_rows(b),
        "colab_ordered_text_tokens_sha256": hash_rows(text_old),
        "swift_ordered_text_tokens_sha256": hash_rows(text_new),
        "exact_aligned_dream_index_batches": sum(x == y for x,y in zip(left["dream"],right["dream"],strict=True)),
    }


def main():
    assert digest_file(REFERENCE / CACHE) == DIGESTS[CACHE]
    cache = torch.load(verified_source(REFERENCE, CACHE), weights_only=True, map_location="cpu", mmap=True)
    day_settings = read_json(REFERENCE / "run30_gpt2medium/settings30.json")
    options = Settings()
    a = day_settings["A"]
    assert (options.day_windows, options.batch_size, options.held_out_windows, options.passes,
            options.pool_size, options.block_steps, options.held_dreams) == (
                a["day"], a["batch"], a["ref"], a["passes"], a["pool"], a["rem"], a["hold"])
    assert day_settings["SCHEDULE"][0][:2] == ["code", 6]
    assert day_settings["gpu"] == "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    assert torch.__version__.split("+")[0] == day_settings["torch"].split("+")[0]
    windows = cache["train"]["code"][:options.day_windows].tolist()
    assert len(set(map(tuple, windows))) == len(windows)
    cases = []
    for seed in (0, 1):
        for arm,name in REFERENCE_FILES.items():
            left = colab_plan(arm, seed, a)
            right = native_plan(arm, seed, options)
            row = read_json(verified_source(REFERENCE, name))[arm][str(seed)][1]
            assert row["night"] == 1
            counts = (row["text_batches"], row["dream_batches"], row["rem_batches"])
            for plan in (left,right):
                assert len(plan["held"]) == 32 and len(plan["train"]) == 608
                assert set(plan["held"]).isdisjoint(plan["train"])
                assert set(plan["held"]) | set(plan["train"]) == set(range(640))
                assert Counter(index for batch in plan["text"] for index in batch) == {i:3 for i in plan["train"]}
                assert (len(plan["text"]), plan["interleaved_dream_steps"],
                        len(plan["dream"]) - plan["interleaved_dream_steps"]) == counts
            if arm == "day_whole_morning_evening_once":
                assert left["day_text_steps"] == right["day_text_steps"] == 38
                assert right["probes"][1:-1] == [
                    {"label":"0.25","arrival":10}, {"label":"0.5","arrival":19},
                    {"label":"0.75","arrival":29}, {"label":"before_evening","arrival":38}]
            metrics = pair_metrics(left,right,windows)
            assert metrics["exact_aligned_batches"] == 0 and metrics["same_held_indices"] < 32
            print(arm, "seed", seed, "| holdout", metrics["same_held_indices"], "/32 | train",
                  metrics["same_train_indices"], "/608 | aligned text steps", metrics["exact_aligned_batches"],
                  "/114 | aligned text positions", metrics["same_aligned_window_positions"], "/1824", flush=True)
            cases.append({"arm":arm,"seed":seed,"archives":name,"budgets":counts,"overlap":metrics,
                          "colab":left,"swift":right})
    for seed in (0,1):
        by_arm = {row["arm"]:row for row in cases if row["seed"] == seed}
        dream, control = (by_arm[name] for name in ("finetune_free", "finetune_nodream"))
        assert dream["colab"]["held"] == control["colab"]["held"]
        assert dream["colab"]["text"][:38] == control["colab"]["text"][:38]
        assert dream["colab"]["text"][38:] != control["colab"]["text"][38:]
        assert dream["swift"]["text"] == control["swift"]["text"]
    write_json(HERE / "day1-batch-audit.json", {
        "source_cache_sha256": DIGESTS[CACHE], "day": DAY, "domain": "code",
        "window_tokens": len(windows[0]), "day_windows_sha256": hash_rows(windows),
        "swift_schedule_sha256": digest_file(HERE / "swift-source/continual_schedule.py"),
        "torch": torch.__version__, "cases": cases,
    })


if __name__ == "__main__":
    main()