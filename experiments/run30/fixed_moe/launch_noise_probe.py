"""Evaluate final adaptive Run 30 checkpoints in the offline image."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import time

from launch import ROOT, monitor

ARMS = ("traffic", "uniform")
EXTERNAL_FILES = ("sources.json", "web.parquet", "c4.json.gz", "pile.parquet")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traffic", type=Path)
    parser.add_argument("uniform", type=Path)
    parser.add_argument("external", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gpu", type=int, choices=range(4), default=0)
    parser.add_argument("--half-uniform", type=Path, help="Include the completed 50/50 run")
    args = parser.parse_args()
    runs = ROOT / "runs"
    sources = {arm: getattr(args, arm).resolve() for arm in ARMS}
    if args.half_uniform is not None:
        sources["half"] = args.half_uniform.resolve()
    external, out = args.external.resolve(), args.out.resolve()
    if out.parent != runs:
        parser.error("Use an output under the checkout runs directory")
    if not out.name.startswith("run30-fixed-moe-noise-probe-"):
        parser.error("Use a new run30-fixed-moe-noise-probe-* output directory")
    for run in sources.values():
        for name in ("last.pt", "complete.json"):
            if not (run / "adaptive" / name).is_file():
                parser.error(f"Missing completed adaptive checkpoint: {run}")
    benchmark = os.environ.get("CL_BENCHMARK")
    for name in (() if benchmark else EXTERNAL_FILES):
        if not (external / name).is_file():
            parser.error(f"Missing external source: {name}")

    with (runs / ".continual-learning.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir()
        inputs = out / "input"
        snapshots = [(arm, run / "adaptive", ("last.pt", "complete.json")) for arm, run in sources.items()]
        if not benchmark:
            snapshots.append(("external", external, EXTERNAL_FILES))
        for label, src, files in snapshots:
            target = inputs / label
            target.mkdir(parents=True)
            for name in files:
                shutil.copy2(src / name, target / name)
                (target / name).chmod(0o400)
        (out / "probe.json").write_text(json.dumps({arm: str(path) for arm, path in sources.items()}, indent=2) + "\n")
        return monitor(out, [], time.time() + 1800, [args.gpu], worker="route_noise_probe.py")


if __name__ == "__main__":
    raise SystemExit(main())
