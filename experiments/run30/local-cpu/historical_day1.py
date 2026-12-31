"""Compile and check day-one batch order for the three archived Run 30/31 arms."""
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch

from swift_training.continual_schedule import Settings, plan_day

REFERENCE = Path("/reference/local-cpu/day1-batch-audit.json")
ARCHIVE = Path("/baseline/local-cpu/day1-batch-audit.json")
ARCHIVE_SHA = "6dc6d6dcf86f14774089f058559aa05d989ad936ae7381be9aaf33e55983f04d"
ARMS = ("finetune_free", "finetune_nodream", "day_whole_morning_evening_once")


def historical_day1(arm, seed):
    if arm not in ARMS or seed not in (0, 1):
        raise ValueError("This check covers the six archived day-one cases")
    settings = Settings()
    native = plan_day(arm, seed=seed, day=1, settings=settings)
    shared = torch.Generator().manual_seed(1_000_003 * (seed + 1) + 7919)
    order = torch.randperm(settings.day_windows, generator=shared).tolist()
    held = tuple(order[:settings.held_out_windows])
    train = tuple(order[settings.held_out_windows:])
    text_rng, dream_rng = shared, shared
    if arm == "day_whole_morning_evening_once":
        text_rng = torch.Generator().manual_seed(9_000_011 * (seed + 1) + 7919)
        dream_rng = torch.Generator().manual_seed(5_000_011 * (seed + 1) + 7919)
    size = settings.batch_size
    text_pass, pos = (), 0
    events = []
    for event in native.events:
        if event.kind == "text":
            if pos == len(text_pass):
                text_pass = train if event.phase == "day" else tuple(
                    train[i] for i in torch.randperm(len(train), generator=text_rng).tolist()
                )
                pos = 0
            event = replace(event, indices=text_pass[pos:pos + size])
            pos += size
        elif event.kind == "dream":
            indices = torch.randperm(settings.pool_size, generator=dream_rng)[:size].tolist()
            event = replace(event, indices=tuple(indices))
        events.append(event)
    return replace(native, held_out=held, train=train, events=tuple(events))


def main():
    raw = ARCHIVE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Unexpected reference audit")
    original, measured = json.loads(raw), json.loads(REFERENCE.read_bytes())
    if original["cases"] != measured["cases"]:
        raise ValueError("Fresh Linux batch audit diverges from the Windows reference")
    cases = []
    for case in original["cases"]:
        arm, seed = case["arm"], case["seed"]
        expected = case["colab"]
        plan = historical_day1(arm, seed)
        if list(plan.held_out) != expected["held"] or list(plan.train) != expected["train"]:
            raise ValueError(f"Split mismatch for {arm}, seed {seed}")
        counts = {}
        for kind in ("text", "dream"):
            indices = [list(event.indices) for event in plan.events if event.kind == kind]
            if indices != expected[kind]:
                raise ValueError(f"{kind} batch mismatch for {arm}, seed {seed}")
            counts[kind] = len(indices)
        cases.append({"arm": arm, "seed": seed, "held_out": len(plan.held_out), **counts})
    if {(row['arm'], row['seed']) for row in cases} != {(arm, seed) for arm in ARMS for seed in (0, 1)}:
        raise ValueError("Missing case")
    report = {"day": 1, "reference": "reconstructed Colab CPU index streams", "cases": cases,
              "archive_sha256": ARCHIVE_SHA}
    out = REFERENCE.with_name("historical-day1-order.json")
    out.write_text(json.dumps(report, indent=2) + "\n")
    print("Six historical day-one index streams matched", flush=True)


if __name__ == "__main__":
    main()
