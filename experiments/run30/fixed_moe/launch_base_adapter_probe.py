"""Evaluate day 38 and the last saved dedicated-base checkpoint offline."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import time

from launch import ROOT, monitor
from launch_noise_probe import EXTERNAL_FILES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("external", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gpu", type=int, choices=range(4), default=0)
    args = parser.parse_args()
    runs = ROOT / "runs"
    source, external, out = (path.resolve() for path in (args.source, args.external, args.out))
    if out.parent != runs:
        parser.error("Use an output under the checkout runs directory")
    if not out.name.startswith("run30-fixed-moe-base-adapter-probe-"):
        parser.error("Use a new run30-fixed-moe-base-adapter-probe-* output directory")
    status = json.loads((source / "status.json").read_bytes())
    if status["reason"] not in ("completed", "deadline"):
        parser.error("Use a finished training run with a pinned day-38 checkpoint")
    checkpoint_files = ("day38.pt", "day38.json", "last.pt", "records.json")
    inputs = [(source / "adaptive", "checkpoints", checkpoint_files)]
    if not os.environ.get("CL_BENCHMARK"):
        inputs.append((external, "external", EXTERNAL_FILES))
    for src, _, files in inputs:
        if any(not (src / name).is_file() for name in files):
            parser.error(f"Missing files in {src}")

    with (runs / ".continual-learning.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir()
        for src, label, files in inputs:
            target = out / "input" / label
            target.mkdir(parents=True)
            for name in files:
                shutil.copy2(src / name, target / name)
                (target / name).chmod(0o400)
        return monitor(out, [], time.time() + 1800, [args.gpu], worker="route_base_adapter_probe.py")


if __name__ == "__main__":
    raise SystemExit(main())
