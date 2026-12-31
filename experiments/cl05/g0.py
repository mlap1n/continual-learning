"""Audit the completed CL-05 matrix and calculate report metrics from persisted measurements."""

import csv
from datetime import datetime
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys


FIRST_PHASE = {"code": (1, 6), "german": (7, 12), "dutch": (15, 20),
               "pubmed": (21, 26), "french": (27, 27)}
REFERENCE = {
    "finetune_free": {"learned": 2.870, "lost": 0.041, "web_end": 3.461, "drift": 0.215, "taught": -0.775},
    "day_whole_morning_evening_once": {
        "learned": 2.872, "lost": 0.042, "web_end": 3.462, "drift": 0.219, "taught": -0.777},
    "finetune_nodream": {"learned": 2.949, "lost": 0.207, "web_end": 3.704, "drift": 0.533, "taught": -0.968},
}
LIMITS = {"learned": 0.04, "lost": 0.04, "web_end": 0.03, "drift": 0.05}
PROBE_GROUPS = {"new": [1, 7, 21, 27], "return": [13, 14, *range(30, 39)], "all": list(range(1, 39))}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def elapsed(run):
    return (datetime.fromisoformat(run["finished_at"]) - datetime.fromisoformat(run["started_at"])).total_seconds()


def peak_driver(dirpaths, gpu):
    peak = 0
    samples = 0
    for directory in dirpaths:
        path = directory / "gpu-usage.csv"
        if path.is_file():
            with path.open(encoding="utf-8") as stream:
                for row in csv.reader(stream, skipinitialspace=True):
                    if len(row) == 3 and row[1].strip() == str(gpu) and row[2].strip().isdigit():
                        peak = max(peak, int(row[2]))
                        samples += 1
    return {"peak_mib": peak, "samples": samples}


def probe_metrics(nights):
    out = {}
    for group, days in PROBE_GROUPS.items():
        selected = [nights[day - 1] for day in days]
        measures = {}
        for mark in ("0.25", "0.5", "0.75", "before_evening", "1"):
            holdout, web = [], []
            for item in selected:
                probes = item["probes"]
                if mark in probes:
                    holdout.append(probes["0"]["day_holdout_ce"] - probes[mark]["day_holdout_ce"])
                    web.append(probes[mark]["web_ce"] - probes["0"]["web_ce"])
            if holdout:
                measures[mark] = {"day_holdout_ce_gain": mean(holdout), "web_ce_shift": mean(web),
                                  "worst_web_ce_shift": max(web), "days": len(web)}
        out[group] = measures
    return out


def scores(baseline, nights):
    history = [baseline, *[day["held_out_ce_nats"] for day in nights]]
    domains = {}
    for name, (first, end) in FIRST_PHASE.items():
        key = name + "_val"
        learned = history[end][key]
        last = history[-1][key]
        domains[name] = {"first_day": first, "first_phase_end": end, "first_phase_ce": learned,
                         "final_ce": last, "lost": last - learned,
                         "taught": learned - history[first - 1][key]}
    metrics = {
        "learned": mean(d["first_phase_ce"] for d in domains.values()),
        "final_domain_ce": mean(d["final_ce"] for d in domains.values()),
        "taught": mean(d["taught"] for d in domains.values()),
        "lost": mean(d["lost"] for d in domains.values()),
        "web_end": history[-1]["web"],
        "web_rise": history[-1]["web"] - history[0]["web"],
        "c4_end": history[-1]["c4"],
        "c4_rise": history[-1]["c4"] - history[0]["c4"],
        "pile_end": history[-1]["pile"],
        "pile_rise": history[-1]["pile"] - history[0]["pile"],
        "drift_runner_129": nights[-1]["original_drift_kl"],
        "anchor_kl_mean": mean(day["anchor_kl"] for day in nights),
    }
    return metrics, domains, history


def collect(root, matrix, gpu, arm, seed, drift_rows):
    folder = root / arm / f"seed-{seed}"
    completed = (folder / "completed-attempt").read_text().strip()
    attempt = folder / f"attempt-{completed}"
    app = read(attempt / "output/report.json")
    run = read(attempt / "run.json")
    nights = app["days"]
    assert run["status"] == "completed", attempt
    assert (app["identity"]["arm"], app["identity"]["seed"], app["identity"]["micro_batch"]) == (arm, seed, 2)
    assert app["identity"]["snapshot"]["protocol_sha256"] == matrix["protocol_sha256"]
    assert run["project_sha256"] == matrix["project_sha256"] and run["image_id"] == matrix["image_id"]
    assert run["plan"]["cards"] == [int(gpu)]
    assert [d["day"] for d in nights] == list(range(1, 39)), attempt
    dreams = 0 if arm == "finetune_nodream" else 274
    phases = {}
    for day in nights:
        assert (day["text_steps"], day["dream_steps"]) == (114, dreams), attempt
        assert sum(pool["count"] for pool in day["pools"]) == (2048 if dreams else 0)
        assert all(math.isfinite(v) for v in day["held_out_ce_nats"].values())
        assert math.isfinite(day["anchor_kl"]) and math.isfinite(day["original_drift_kl"])
        for phase, seconds in day["phase_wall_seconds"].items():
            phases[phase] = phases.get(phase, 0) + seconds
        if arm == "day_whole_morning_evening_once":
            assert "before_evening" in day["probes"], attempt

    attempts = sorted(folder.glob("attempt-*/run.json"))
    sessions = [read(path) for path in attempts]
    raw_driver = peak_driver([path.parent for path in attempts], int(gpu))
    assert raw_driver["samples"] > 0, attempt
    memory = [device["peak_reserved_bytes"] for day in nights for device in day["devices"]]
    weights = attempt / "output/export/model.safetensors"
    assert weights.is_file() and (weights.parent / "tokenizer.json").is_file()
    paths = sorted((attempt / "output/checkpoints").glob("day-*"))
    if app["resumed_from_day"] <= 36:
        assert [p.name for p in paths] == ["day-0037", "day-0038"], attempt
    elif app["resumed_from_day"] == 37:
        assert [p.name for p in paths] == ["day-0038"], attempt
    metrics, domains, ce = scores(app["baseline_held_out_ce_nats"], nights)
    drift = drift_rows[str(seed)]
    metrics["drift"] = drift["arms"][arm]
    return {
        "arm": arm, "seed": seed, "gpu": int(gpu), "attempt": str(attempt),
        "metrics": metrics, "domains": domains, "ce_by_day": ce,
        "same_day": probe_metrics(nights),
        "day1_pools": [pool["sha256"] for pool in nights[0]["pools"]],
        "phase_seconds": phases, "optimizer_steps": 38 * (114 + dreams),
        "mean_text_step_seconds": phases["text"] / (114 * 38),
        "mean_dream_step_seconds": phases["dream"] / (dreams * 38) if dreams else None,
        "mean_day_phase_minutes": mean(sum(day["phase_wall_seconds"].values()) for day in nights) / 60,
        "peak_torch_reserved_bytes": max(memory), "driver": raw_driver,
        "wall_seconds": sum(elapsed(session) for session in sessions),
        "started_at": sessions[0]["started_at"], "finished_at": sessions[-1]["finished_at"],
        "initial_checkpoint": app["resumed_from_day"],
    }


def within_tolerance(arm, metrics):
    if arm == "finetune_nodream":
        return None
    ref = REFERENCE[arm]
    return {key: {"value": metrics[key], "reference": ref[key], "delta": metrics[key] - ref[key],
                  "tolerance": limit, "within": abs(metrics[key] - ref[key]) <= limit}
            for key, limit in LIMITS.items()}


def summarize(root):
    matrix = read(root / "matrix.json")
    assert (root / "control/exit").read_text().strip() == "0"
    drift_rows = read(root / "control/drift-257.json")
    cases = [collect(root, matrix, gpu, arm, seed, drift_rows)
             for gpu, jobs in matrix["lanes"].items() for arm, seed in jobs]
    assert len(cases) == 6
    pool_equivalence = {}
    for seed in (0, 1):
        night, once = [next(case for case in cases if case["arm"] == arm and case["seed"] == seed)
                       for arm in ("finetune_free", "day_whole_morning_evening_once")]
        pool_equivalence[seed] = night["day1_pools"] == once["day1_pools"]
    arms = {}
    for arm in REFERENCE:
        selected = sorted((r for r in cases if r["arm"] == arm), key=lambda r: r["seed"])
        assert [r["seed"] for r in selected] == [0, 1]
        means = {key: mean(r["metrics"][key] for r in selected) for key in selected[0]["metrics"]}
        std = {key: stdev(r["metrics"][key] for r in selected) for key in means}
        arms[arm] = {"means": means, "sample_sd": std, "historical": REFERENCE[arm],
                     "mean_g0": within_tolerance(arm, means),
                     "seed_g0": {r["seed"]: within_tolerance(arm, r["metrics"]) for r in selected}}
    return {"matrix": matrix, "cases": cases, "arms": arms, "day1_pool_equivalence": pool_equivalence,
            "gpu_hours": sum(r["wall_seconds"] for r in cases) / 3600}


if __name__ == "__main__":
    root = Path(sys.argv[1])
    print(json.dumps(summarize(root), ensure_ascii=False, indent=2, allow_nan=False))
