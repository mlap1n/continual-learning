"""Launch the held-out routing comparison from completed Run 30 arms."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import time

from launch import ROOT, monitor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gpu", type=int, choices=range(4), default=0)
    parser.add_argument("--previous", type=Path, help="Compare NLL routers against the saved 16-token classifier")
    parser.add_argument("--full-window-from", type=Path, help="Reuse a completed NLL probe for full-window scoring")
    args = parser.parse_args()
    source, dest = args.source.resolve(), args.out.resolve()
    runs = ROOT/"runs"
    if dest.parent != runs or not dest.name.startswith("run30-fixed-moe-router-probe-"):
        parser.error("Use local run paths and a run30-fixed-moe-router-probe-* output")
    with (runs/".continual-learning.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for arm in ("single","fixed"):
            if not (source/arm/"complete.json").is_file() or not (source/arm/"last.pt").is_file():
                raise SystemExit(f"Both source arms must be complete: {source}")
        previous = args.previous.resolve() if args.previous else None
        if previous is not None and (not (previous/"router-candidates.pt").is_file()):
            parser.error("--previous must be a run with router-candidates.pt")
        cost_run = args.full_window_from.resolve() if args.full_window_from else None
        if cost_run is not None and (previous is None
                or any(not (cost_run/name).is_file() for name in ("cost-router.pt", "comparison.json"))):
            parser.error("--full-window-from requires --previous and a completed NLL probe")
        dest.mkdir()
        for arm in ("single","fixed"):
            p = dest/"input"/arm
            p.mkdir(parents=True)
            for name in ("last.pt","complete.json"):
                shutil.copy2(source/arm/name, p/name)
                (p/name).chmod(0o400)
        worker = "route_probe.py"
        settings = dict(source=str(source), prefix_lengths=[16,32,64], cutoff=64, gpu=args.gpu)
        if previous is not None:
            snapshot = dest/"input/previous/router-candidates.pt"
            snapshot.parent.mkdir()
            shutil.copy2(previous/snapshot.name,snapshot)
            snapshot.chmod(0o400)
            worker = "route_cost_probe.py"
            settings.update(previous=str(previous),prefix_lengths=[16])
        if cost_run is not None:
            cost_input = dest/"input/cost"
            cost_input.mkdir()
            for name in ("cost-router.pt", "comparison.json"):
                shutil.copy2(cost_run/name, cost_input/name)
                (cost_input/name).chmod(0o400)
            settings.update(full_window_from=str(cost_run),cutoff=1)
        (dest/"probe.json").write_text(json.dumps(settings,indent=2)+"\n")
        return monitor(dest, [], time.time()+2700, [args.gpu], worker=worker)


if __name__ == "__main__":
    raise SystemExit(main())
