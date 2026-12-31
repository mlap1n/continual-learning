"""Read durable progress for the CL-05 matrix without writing run files."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys


def read(path):
    return json.loads(path.read_text())


def tail_step(path):
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 16384))
        lines = stream.read().splitlines()
    for line in reversed(lines):
        try:
            record = json.loads(line)
            if isinstance(record, dict) and "day" in record and "step" in record:
                return [record["day"], record["step"]]
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass
    return None


def case(root, gpu, arm, seed):
    folder = root / arm / f"seed-{seed}"
    status = folder / "status"
    result = {"arm": arm, "seed": seed, "gpu": int(gpu), "state": "queued", "days": 0}
    if not status.is_file():
        return result
    state = status.read_text().strip()
    result["state"] = state.split()[0]
    if match := re.search(r"attempt=(\d+)", state):
        attempt = folder / ("attempt-" + match[1])
        result["attempt"] = match[1]
        progress = attempt / "output/report.json"
        completion = attempt / "run.json"
        if completion.is_file():
            run = read(completion)
            result["container"] = run["container"]
            result["run_status"] = run["status"]
            result["started_at"] = run["started_at"]
        if progress.is_file():
            days = read(progress)["days"]
            result["days"] = len(days)
            if days:
                result["last_day_phase_min"] = round(sum(days[-1]["phase_wall_seconds"].values()) / 60, 1)
        step = tail_step(attempt / "output/telemetry-rank0.jsonl")
        if step is not None:
            result["latest_step"] = step
        if result["state"] == "failed" and (attempt / "train.log").is_file():
            with (attempt / "train.log").open("rb") as stream:
                stream.seek(max(0, (attempt / "train.log").stat().st_size - 4096))
                result["error"] = stream.read().decode(errors="replace").splitlines()[-8:]
    return result


def status(root):
    matrix = read(root / "matrix.json")
    control = root / "control/exit"
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "matrix_exit": int(control.read_text()) if control.is_file() else None,
        "runs": [case(root, gpu, arm, seed) for gpu, jobs in matrix["lanes"].items() for arm, seed in jobs],
    }


if __name__ == "__main__":
    print(json.dumps(status(Path(sys.argv[1])), ensure_ascii=False))
