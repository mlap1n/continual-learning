"""Launch a bounded, resumable fixed-LoRA experiment in the offline project image."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time
from uuid import uuid4

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cpu_runner import ROOT, REFERENCE, MODEL, IMAGE, cpu_ticks, memory, usage

RUNTIME = HERE.parent / "replay_runtime.py"

LIMIT, CPUS, RAM_GIB = .85, 2, 12


def command(*args):
    return sp.check_output(args, timeout=30, text=True).strip()


def sample(previous):
    current = cpu_ticks()
    used, total = memory()
    cards = {}
    fields = "index,uuid,utilization.gpu,memory.used,memory.total,power.draw,power.default_limit"
    for row in command("nvidia-smi", "--query-gpu="+fields, "--format=csv,noheader,nounits").splitlines():
        index, uuid, utilization, ram, capacity, watts, rated = map(str.strip, row.split(","))
        cards[int(index)] = dict(uuid=uuid, busy=float(utilization), vram=float(ram),
            capacity=float(capacity), watts=float(watts), rated=float(rated))
    metrics = dict(time=time.time(), cpu=usage(previous, current), ram=used/total,
        gpu_busy=sum(c["busy"] for c in cards.values())/(100*len(cards)),
        gpu_power=sum(c["watts"] for c in cards.values())/sum(c["rated"] for c in cards.values()),
        max_vram=max(c["vram"]/c["capacity"] for c in cards.values()))
    return current, cards, metrics


def monitor(out, options, timeout, gpu, *, worker="train.py", cpus=CPUS):
    old = cpu_ticks()
    time.sleep(2)
    old, cards, before = sample(old)
    if any(cards[i]["vram"] > 400 or cards[i]["busy"] > 5 for i in gpu):
        raise SystemExit("Selected GPUs are busy")
    used, total = memory()
    if before["cpu"]+cpus/os.cpu_count() > LIMIT or (used+RAM_GIB*1024**3)/total > LIMIT:
        raise SystemExit("Insufficient node headroom")
    visible = ",".join(cards[i]["uuid"] for i in gpu)
    name = f"{out.name}-{uuid4().hex[:8]}"
    args = ["docker", "run", "-d", "--name", name, "--restart=no", "--network=none",
        "--gpus", '"device='+visible+'"', "--cpus", str(cpus), "--memory", f"{RAM_GIB}g",
        "--memory-swap", f"{RAM_GIB}g", "--shm-size", "1g", "--pids-limit", "192",
        "--user", f"{os.getuid()}:{os.getgid()}"]
    env = dict(CUDA_VISIBLE_DEVICES=visible, HOME="/tmp", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    for key, value in env.items():
        args.extend(["-e", f"{key}={value}"])
    paths = [(HERE,"/app","ro"), (REFERENCE,"/reference","ro"), (MODEL,"/model","ro"),
             (RUNTIME,"/runtime/replay_runtime.py","ro"), (out,"/output","rw")]
    benchmark = os.environ.get("CL_BENCHMARK")
    if benchmark and worker != "train.py":
        module = HERE.parent / "benchmark"
        windows = Path(benchmark).resolve() / "windows.pt"
        if not windows.is_file():
            raise ValueError(f"Missing benchmark: {windows}")
        paths.extend(((module, "/bench", "ro"), (windows, "/audit/windows.pt", "ro"),
                      (module / "manifest.json", "/audit/manifest.json", "ro")))
    for host, guest, mode in paths:
        args.extend(["-v", f"{host}:{guest}:{mode}"])
    remaining = int(timeout-time.time())
    if remaining <= 5:
        raise SystemExit("Run deadline already elapsed")
    args.extend(["-e", "PYTHONPATH=/app:/runtime:/bench", "-w", "/app", "--entrypoint", "timeout",
                 IMAGE, "--kill-after=3s", str(remaining-2), "python", "-Bu", f"/app/{worker}", *options])
    cid = command(*args)
    limits = ("cpu", "ram", "gpu_busy", "gpu_power", "max_vram")
    peaks = dict.fromkeys(limits, 0.0)
    reason, rc = "interrupted", 1
    (out/"status.json").write_text(json.dumps(dict(reason="running", container=cid, gpu=gpu))+"\n")
    print(f"{out}: {cid}", flush=True)
    try:
        with (out/"telemetry.jsonl").open("a", buffering=1) as log:
            while True:
                time.sleep(2)
                old, cards, reading = sample(old)
                print(json.dumps(reading), file=log)
                for key in limits:
                    peaks[key] = max(peaks[key], reading[key])
                state = json.loads(command("docker", "inspect", "-f", "{{json .State}}", cid))
                if not state["Running"]:
                    rc = state["ExitCode"]
                    reason = "completed" if rc == 0 else "deadline" if rc == 124 else "worker_failed"
                    break
                top = max(limits, key=reading.get)
                if reading[top] > LIMIT:
                    reason = f"node_limit_{top}"
                    break
                if time.time() >= timeout:
                    reason = "deadline"
                    break
    finally:
        sp.run(["docker", "stop", "-t", "2", cid], stdout=sp.DEVNULL, timeout=25, check=False)
        with (out/"console.log").open("ab") as log:
            sp.run(["docker", "logs", cid], stdout=log, stderr=sp.STDOUT, timeout=25, check=False)
        status = dict(reason=reason, exit_code=rc, end_epoch=time.time(), deadline_epoch=timeout,
                      peaks=peaks, limit=LIMIT, container=cid, gpu=gpu)
        tmp = out/"status.tmp"
        tmp.write_text(json.dumps(status, indent=2)+"\n")
        tmp.replace(out/"status.json")
        sp.run(["docker", "rm", cid], stdout=sp.DEVNULL, timeout=25, check=False)
    print(reason, flush=True)
    return rc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", choices=("single", "fixed", "adaptive", "both"), default="both")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hours", type=float, default=12)
    parser.add_argument("--gpu", nargs="+", type=int, default=[0,1])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--migrate-gpus", action="store_true")
    parser.add_argument("--traffic-top-k", type=int, choices=(2, 3), default=2)
    quotas = parser.add_mutually_exclusive_group()
    quotas.add_argument("--uniform-dreams", action="store_true", help="Split adaptive dreams equally across experts")
    quotas.add_argument("--half-uniform-dreams", action="store_true",
                        help="Split half the slots equally and half by adaptive traffic")
    parser.add_argument("--base-dreams", action="store_true",
                        help="Run 76 days with frozen GPT-2 also contributing dreams")
    parser.add_argument("--base-lora", action="store_true",
                        help="Distill frozen GPT-2 dreams into a sixth routable adapter")
    args = parser.parse_args()
    if args.base_lora and not args.base_dreams:
        parser.error("--base-lora requires --base-dreams")
    if args.base_dreams and not (args.arm == "adaptive" and args.half_uniform_dreams):
        parser.error("--base-dreams requires adaptive 50/50 quotas")
    out = args.out.resolve()
    if out.parent != ROOT/"runs" or not out.name.startswith("run30-fixed-moe-"):
        parser.error("Use a new runs/run30-fixed-moe-* directory")
    if not 0 < args.hours <= 12 or len(args.gpu) not in (2,4) or len(set(args.gpu)) != len(args.gpu) or not all(0 <= i < 4 for i in args.gpu):
        parser.error("Set a 0–12 h budget and two or four distinct GPUs")
    if args.stop_after is not None and args.stop_after < 1:
        parser.error("stop-after must be positive")
    if args.migrate_gpus and not args.resume:
        parser.error("--migrate-gpus requires --resume")
    identity = dict(arm=args.arm,seed=args.seed,smoke=args.smoke,gpu=args.gpu)
    if args.arm == "adaptive":
        identity["traffic_top_k"] = args.traffic_top_k
        if args.uniform_dreams:
            identity["uniform_dreams"] = True
        if args.half_uniform_dreams:
            identity["half_uniform_dreams"] = True
        if args.base_dreams:
            identity["base_dreams"] = True
            if args.base_lora:
                identity["base_lora"] = True
    elif args.traffic_top_k != 2 or args.uniform_dreams or args.half_uniform_dreams:
        parser.error("Traffic and dream quota options require --arm adaptive")
    with (ROOT/"runs/.continual-learning.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = out/"launch.json"
        if args.resume:
            saved = json.loads(manifest.read_bytes())
            if saved["identity"] != identity:
                prior = saved["identity"]
                valid = (args.migrate_gpus and len(prior["gpu"]) == 2 and len(args.gpu) == 4
                         and args.gpu[:2] == prior["gpu"] and dict(prior, gpu=args.gpu) == identity)
                if not valid:
                    parser.error("Resume requires the original run options or an explicit two-to-four GPU migration")
                saved.setdefault("gpu_history", []).append(dict(before=prior["gpu"], after=args.gpu, epoch=time.time()))
                saved["identity"] = identity
                pending = manifest.with_suffix(".tmp")
                pending.write_text(json.dumps(saved, indent=2)+"\n")
                pending.replace(manifest)
            deadline = saved["deadline_epoch"]
        else:
            out.mkdir()
            deadline = time.time()+3600*args.hours
            manifest.write_text(json.dumps(dict(identity=identity,deadline_epoch=deadline,image=IMAGE), indent=2)+"\n")
        options = ["--arm", args.arm, "--seed", str(args.seed)]
        if args.arm == "adaptive":
            options.extend(["--traffic-top-k", str(args.traffic_top_k)])
        if args.uniform_dreams:
            options.append("--uniform-dreams")
        if args.half_uniform_dreams:
            options.append("--half-uniform-dreams")
        if args.base_dreams:
            options.append("--base-dreams")
        if args.base_lora:
            options.append("--base-lora")
        if args.smoke:
            options.append("--smoke")
        if args.stop_after is not None:
            options.extend(["--stop-after", str(args.stop_after)])
        return monitor(out, options, deadline, args.gpu, cpus=3 if args.base_dreams else CPUS)


if __name__ == "__main__":
    raise SystemExit(main())
