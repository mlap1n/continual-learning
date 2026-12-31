"""Compare the semantic results and full state of two tiny runs."""

import hashlib
import json
from pathlib import Path
import sys

import torch


def identical(first, second, path="state"):
    if isinstance(first, torch.Tensor):
        assert isinstance(second, torch.Tensor), path
        assert first.dtype == second.dtype and torch.equal(first, second), path
    elif isinstance(first, dict):
        assert first.keys() == second.keys(), path
        for key in first:
            identical(first[key], second[key], f"{path}.{key}")
    elif isinstance(first, (list, tuple)):
        for index, (left, right) in enumerate(zip(first, second, strict=True)):
            identical(left, right, f"{path}.{index}")
    else:
        assert first == second, path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def select_days(report):
    return [{key: value for key, value in day.items()
             if key not in ("phase_wall_seconds", "devices")} for day in report["days"]]


def select_steps(path):
    return [{key: value for key, value in json.loads(line).items() if key not in ("seconds", "devices")}
            for line in (path / "telemetry-rank0.jsonl").read_text().splitlines()]


def assert_retained(output, start, end):
    expected = {f"day-{day:04d}" for day in range(max(start, end - 1), end + 1)}
    checkpoints = output / "checkpoints"
    assert {p.name for p in checkpoints.iterdir()} == expected
    for name in expected:
        assert {p.name for p in (checkpoints / name).iterdir()} == {"checkpoint.json", "training_state.pt"}


def compare(root, days=2, pause=1):
    full, paused, resumed = (root / name / "output" for name in ("full", "paused", "resumed"))
    a, b = (read_json(path / "report.json") for path in (full, resumed))
    assert a["baseline_held_out_ce_nats"] == b["baseline_held_out_ce_nats"]
    assert a["identity"] == b["identity"]
    assert b["resumed_from_day"] == pause
    assert [day["day"] for day in b["days"]] == list(range(1, days + 1))
    assert select_days(a) == select_days(b)
    assert select_steps(full) == select_steps(paused) + select_steps(resumed)
    steps = select_steps(full)
    assert len(steps) == 14 * days
    assert_retained(full, 1, days)
    assert_retained(paused, 1, pause)
    assert_retained(resumed, pause + 1, days)

    state_path = f"checkpoints/day-{days:04d}/training_state.pt"
    paths = [path / state_path for path in (full, resumed)]
    left, right = (torch.load(path, map_location="cpu", weights_only=True) for path in paths)
    identical(left, right)
    assert (left["ema"] is not None) == (a["identity"]["arm"] == "day_whole_ema_2day")
    assert (left["cuda_rng"] is not None) == (a["identity"]["device"] == "cuda")
    weights = full / "export/model.safetensors"
    assert weights.read_bytes() == (resumed / "export/model.safetensors").read_bytes()
    assert (full / "export/tokenizer.json").read_bytes() == (resumed / "export/tokenizer.json").read_bytes()
    reexport = root / "reexport" / "output"
    assert (reexport / "export/model.safetensors").read_bytes() == weights.read_bytes()
    assert select_days(read_json(reexport / "report.json")) == select_days(a)
    assert select_steps(reexport) == []
    assert read_json(root / "reexport/run.json")["status"] == "completed"
    if pause >= 3:
        fallback = root / "fallback" / "output"
        assert read_json(root / "fallback/run.json")["status"] == "completed"
        fallback_report = read_json(fallback / "report.json")
        assert fallback_report["resumed_from_day"] == pause - 1
        assert select_days(fallback_report) == select_days(a)
        assert select_steps(fallback) == [step for step in steps if step["day"] >= pause]
        assert (fallback / "export/model.safetensors").read_bytes() == weights.read_bytes()
        assert_retained(fallback, pause, days)
        identical(left, torch.load(fallback / state_path, map_location="cpu", weights_only=True))
    assert not (paused / "export").exists()
    for name, expected in (("full", "completed"), ("paused", "interrupted"),
                           ("resumed", "completed"), ("mismatch", "failed")):
        assert read_json(root / name / "run.json")["status"] == expected
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    print(f"{len(steps)} steps, retained days and resume comparisons passed, export sha256={digest}")


if __name__ == "__main__":
    compare(Path(sys.argv[1]), *map(int, sys.argv[2:]))
