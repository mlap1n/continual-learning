"""Run one of the imported Run 30 experiments within the CPU resource budget."""
import argparse
import fcntl
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REFERENCE = Path(os.environ.get("CL_REFERENCE", ROOT / "data/reference")).resolve()
MODEL = Path(os.environ.get("CL_MODELS", ROOT / "models")).resolve() / "gpt2-medium"
IMAGE = os.environ.get("CL_IMAGE", "continual-learning:cu126")
MEM_LIMIT = 8 * 1024**3
CPU_LIMIT = 2
THRESHOLD = 0.70
PILOTS = {
    "audit": (None, []),
    "day0": (None, []),
    "replay": ("replay_pilot.py", ["routing-schedule-results.json"]),
    "single-pool-growth": ("pilot.py", []),
    "layers": ("routing_layers.py", ["results.json"]),
    "schedule": ("routing_schedule.py", ["results.json", "routing-layers-results.json"]),
}


def cpu_ticks():
    fields = [int(v) for v in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
    return sum(fields), fields[3] + fields[4]


def memory():
    data = {row.split(":")[0]: int(row.split()[1]) * 1024
            for row in Path("/proc/meminfo").read_text().splitlines() if row.startswith(("MemTotal:", "MemAvailable:"))}
    return data["MemTotal"] - data["MemAvailable"], data["MemTotal"]


def usage(old, new):
    return 1 - (new[1] - old[1]) / max(new[0] - old[0], 1)


def run(task):
    start = cpu_ticks()
    time.sleep(2)
    current = cpu_ticks()
    used, total = memory()
    if usage(start, current) + CPU_LIMIT / os.cpu_count() > THRESHOLD or (used + MEM_LIMIT) / total > THRESHOLD:
        raise SystemExit("Insufficient headroom for the 70% node limit")
    out = ROOT / "runs" / ("cl08-" + task + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    out.mkdir()
    print(out, flush=True)
    local = out / "local-cpu"
    shutil.copytree(HERE / "local-cpu", local)
    pilot = local / "moe-stream-pilot"
    script, inputs = PILOTS[task]
    for name in inputs:
        shutil.copyfile(REFERENCE / "local-cpu/moe-stream-pilot" / name, pilot / name)
    commands = ["python -B -m unittest discover -s moe-stream-pilot -v", "python -B audit_day1.py",
                "python -B historical_day1.py"]
    if task == "day0":
        commands.append("python -B evaluate_day0_cpu.py --threads 2 --model gpt2-medium-6dcaa7a")
    if script:
        commands.append("python -B -u moe-stream-pilot/" + script)
    if task == "replay":
        commands.append("python -B compare_replay.py /baseline/local-cpu/moe-stream-pilot/replay-results.json "
                        "moe-stream-pilot/replay-results.json replay-comparison.json")
    args = ["docker", "run", "-d", "--name", out.name, "--runtime=runc", "--restart=no", "--network=none",
            "--cpus", str(CPU_LIMIT), "--memory", str(MEM_LIMIT), "--memory-swap", str(MEM_LIMIT),
            "--pids-limit", "128", "--user", f"{os.getuid()}:{os.getgid()}", "--label", "swift-training.cl08=true",
            "-e", "CUDA_VISIBLE_DEVICES=", "-e", "NVIDIA_VISIBLE_DEVICES=void", "-e", "HF_HUB_OFFLINE=1",
            "-e", "TRANSFORMERS_OFFLINE=1", "-e", "CL_CPU_THREADS=2", "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2", "-e", "OPENBLAS_NUM_THREADS=2", "-e", "HF_HOME=/tmp/hf",
            "-e", "PYTHONPATH=/workspace", "-v", f"{ROOT}/swift_training:/workspace/swift_training:ro",
            "-v", f"{REFERENCE}:/baseline:ro", "-v", f"{REFERENCE}:/reference:ro", "-v", f"{local}:/reference/local-cpu:rw",
            "-v", f"{MODEL}:/reference/local-cpu/gpt2-medium-6dcaa7a:ro",
            "-v", f"{HERE}/swift-training/tools:/reference/swift-training/tools:ro",
            "-w", "/reference/local-cpu", "--entrypoint", "bash", IMAGE, "-ec", " && ".join(commands)]
    cid = subprocess.check_output(args, text=True).strip()
    reason = "interrupted"
    status = 1
    try:
        with (out / "telemetry.jsonl").open("w", buffering=1) as log:
            while True:
                time.sleep(3)
                previous, current = current, cpu_ticks()
                cpu = usage(previous, current)
                used, total = memory()
                mem = used / total
                print(json.dumps({"time": time.time(), "cpu": cpu, "ram": mem}), file=log)
                state = json.loads(subprocess.check_output(["docker", "inspect", "-f", "{{json .State}}", cid]))
                if not state["Running"]:
                    status = state["ExitCode"]
                    reason = "completed" if status == 0 else "container_failed"
                    break
                if max(cpu, mem) > THRESHOLD:
                    reason = "host_load_exceeded"
                    break
    finally:
        subprocess.run(["docker", "stop", "-t", "2", cid], stdout=subprocess.DEVNULL, check=False)
        with (out / "console.log").open("wb") as console:
            subprocess.run(["docker", "logs", cid], stdout=console, stderr=subprocess.STDOUT, check=False)
        record = {"task": task, "exit_code": status, "reason": reason, "container": cid,
                  "image": IMAGE, "cpus": CPU_LIMIT, "ram_bytes": MEM_LIMIT, "gpu_count": 0,
                  "limit_fraction": THRESHOLD, "sample_seconds": 3}
        (out / "status.json").write_text(json.dumps(record, indent=2) + "\n")
        subprocess.run(["docker", "rm", cid], stdout=subprocess.DEVNULL, check=True)
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=PILOTS)
    task = parser.parse_args().task
    with (ROOT / "runs/.continual-learning.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise SystemExit(run(task))
