"""Extract comparable case summaries from the native runner and the NVIDIA driver."""

import csv
from datetime import datetime
import json
from pathlib import Path
from statistics import mean, median


def read(path):
    return json.loads(path.read_text())


def timings(path):
    groups = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        groups.setdefault(row["kind"], []).append(row["seconds"])
    return {kind: {"steps": len(times), "mean_seconds": mean(times), "median_seconds": median(times)}
            for kind, times in groups.items()}


def summary(name, expected):
    path = Path("runs") / name
    host = read(path / "run.json")
    assert host["status"] == "completed", name
    saved = read(path / "output/report.json")
    day, = saved["days"]
    assert (day["text_steps"], day["dream_steps"]) == expected
    case = host["plan"]["swift"]
    physical, = host["plan"]["cards"]
    rows = list(csv.reader((path / "gpu-usage.csv").read_text().splitlines(), skipinitialspace=True))
    usage = [int(row[2]) for row in rows if int(row[1]) == physical and row[2].isdigit()]
    peak, = day["devices"]
    started = datetime.fromisoformat(host["started_at"])
    finished = datetime.fromisoformat(host["finished_at"])
    return {
        "case": name, "arm": saved["identity"]["arm"], "gpu": physical,
        "micro_batch": saved["identity"]["micro_batch"],
        "seed": saved["identity"]["seed"], "image_id": host["image_id"],
        "driver_peak_mib": max(usage), "driver_start_mib": host["gpus"][0]["used_mib_at_launch"],
        "driver_samples": len(usage), **peak, "wall_seconds": (finished - started).total_seconds(),
        "startup_phase_seconds": saved["startup_wall_seconds"],
        "day_phase_seconds": day["phase_wall_seconds"],
        "step_times": timings(path / "output/telemetry-rank0.jsonl"),
        "baseline_held_out_ce_nats": saved["baseline_held_out_ce_nats"],
        "held_out_ce_nats": day["held_out_ce_nats"],
        "anchor_kl": day["anchor_kl"], "original_drift_kl": day["original_drift_kl"],
        "probes": day["probes"], "pools": day["pools"],
        "checkpoint": str((path / "output/checkpoints/day-0001").resolve()),
    }


cases = [
    ("cl04-small-nodream", (114, 0)),
    ("cl04-medium-nodream", (114, 0)),
    ("cl04-medium-night", (114, 274)),
    ("cl04-medium-once", (114, 274)),
]
results = [summary(name, expected) for name, expected in cases]
assert results[2]["pools"] == results[3]["pools"]
print(json.dumps(results, indent=2))
