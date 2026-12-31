"""Command line for planning, launching and auditing Swift runs."""

import csv
from argparse import ArgumentParser, ArgumentTypeError
from dataclasses import asdict
import json
import os
from pathlib import Path
from statistics import mean, median

from .launch import ROOT, build_continual_plan
from .runtime import run


def gpu_ids(value):
    try:
        return tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise ArgumentTypeError("use a comma-separated list of GPU indices") from error


def dump(value):
    print(json.dumps(value, default=str, ensure_ascii=False, indent=2))


def summarize(directory, warmup):
    manifest = json.loads((directory / "run.json").read_text())
    steps = {}
    memory = {}
    for path in sorted((directory / "output").glob("telemetry-rank*.jsonl")):
        rank = path.stem.removeprefix("telemetry-rank")
        for line in path.read_text().splitlines():
            item = json.loads(line)
            step = item["step"]
            if step > warmup:
                steps[step] = max(steps.get(step, 0), item["seconds"])
            for device in item["devices"]:
                physical = manifest["plan"]["cards"][device["cuda_index"]]
                key = f"gpu{physical}"
                memory[key] = max(memory.get(key, 0), device["peak_reserved_bytes"])
    driver = {}
    sample_csv = directory / "gpu-usage.csv"
    if sample_csv.is_file():
        with sample_csv.open(encoding="utf-8") as stream:
            for row in csv.reader(stream, skipinitialspace=True):
                if len(row) == 3 and row[1].isdigit() and row[2].isdigit():
                    key = f"gpu{row[1]}"
                    driver[key] = max(driver.get(key, 0), int(row[2]))
    return {
        "status": manifest["status"],
        "recipe": manifest["plan"]["name"],
        "synchronized_timing": bool(manifest["plan"]["cards"]) and (
            manifest["plan"]["name"] == "gpt2-continual"
            or "SWIFT_TRAINING_SYNC_STEPS=1" in manifest["docker_command"]
        ),
        "measured_steps": len(steps),
        "mean_seconds": round(mean(steps.values()), 4) if steps else None,
        "median_seconds": round(median(steps.values()), 4) if steps else None,
        "peak_driver_gib": {key: round(value / 1024, 3) for key, value in sorted(driver.items())},
        "peak_torch_reserved_gib": {key: round(value / 2**30, 3) for key, value in sorted(memory.items())},
    }


def parser():
    cli = ArgumentParser(prog="python3 -m swift_training")
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List the reconstructed continual-learning recipe")
    for name in ("plan", "run"):
        cmd = commands.add_parser(name, help="Resolve inputs" if name == "plan" else "Run in Docker")
        cmd.add_argument("recipe", choices=("gpt2-continual",))
        cmd.add_argument("--model", required=True, type=Path)
        cmd.add_argument("--train", required=True, type=Path)
        cmd.add_argument("--protocol", type=Path)
        cmd.add_argument("--tokenizer", type=Path)
        cmd.add_argument("--arm", default="day_whole_morning_evening_once")
        cmd.add_argument("--seed", type=int, default=42)
        device = cmd.add_mutually_exclusive_group()
        device.add_argument("--gpus", type=gpu_ids)
        device.add_argument("--cpu", action="store_true")
        cmd.add_argument("--days", type=int, default=1)
        cmd.add_argument("--stop-after-day", type=int)
        cmd.add_argument("--micro-batch", type=int, default=2)
        cmd.add_argument("--resume", type=Path)
        cmd.add_argument("--image", default=os.environ.get("CL_IMAGE"))
        if name == "run":
            cmd.add_argument("--out", required=True, type=Path)
            cmd.add_argument("--cache", default=ROOT / ".cache/runtime", type=Path)
            cmd.add_argument("--benchmark", action="store_true", help="Synchronize CUDA for step timings")
    cmd = commands.add_parser("summarize", help="Summarize timings from a completed run")
    cmd.add_argument("directory", type=Path)
    cmd.add_argument("--warmup", type=int, default=0)
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        if args.command == "list":
            print("gpt2-continual   Reconstructed CL-03/04/05 protocol")
            return 0
        if args.command == "summarize":
            if args.warmup < 0:
                raise ValueError("warmup must be nonnegative")
            dump(summarize(args.directory, args.warmup))
            return 0
        plan = build_continual_plan(
            model=args.model, train=args.train, protocol=args.protocol, tokenizer=args.tokenizer,
            arm=args.arm, seed=args.seed, cards=() if args.cpu else args.gpus or (0,),
            days=args.days, stop_after_day=args.stop_after_day, micro_batch=args.micro_batch,
            resume=args.resume, image=args.image,
        )
        if args.command == "plan":
            dump(asdict(plan))
            return 0
        return run(plan, args.out, args.cache, args.benchmark)
    except (OSError, ValueError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
