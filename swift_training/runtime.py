"""Host-side Docker execution, hardware validation and run provenance."""

from contextlib import contextmanager
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess

from .launch import Mount, ROOT


def _write_manifest(path, data):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(data, default=str, indent=2) + "\n", encoding="utf-8")
    staged.replace(path)


def _gpu_inventory(plan):
    raw = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,name,uuid,compute_cap,memory.total,memory.used",
        "--format=csv,noheader,nounits",
    ], text=True)
    devices = {}
    for row in csv.reader(raw.splitlines(), skipinitialspace=True):
        index, name, uuid, capability, total, used = row
        devices[int(index)] = {"index": int(index), "name": name, "uuid": uuid, "compute_capability": capability,
                               "total_mib": int(total), "used_mib_at_launch": int(used)}
    chosen = []
    for index in plan.cards:
        if index not in devices:
            raise ValueError(f"GPU {index} is unavailable")
        value = devices[index]
        if tuple(map(int, value["compute_capability"].split("."))) < plan.min_cc:
            required = ".".join(map(str, plan.min_cc))
            raise ValueError(f"profile {plan.profile} requires compute capability {required}+; GPU {index} is {value['compute_capability']}")
        chosen.append(value)
    return chosen


def _fingerprint(mount):
    source = mount.source
    if source.is_file():
        paths = [source]
    elif mount.target in ("/inputs/train", "/inputs/validation"):
        paths = [path for path in source.rglob("*") if path.is_file()]
    else:
        patterns = (
            "*.safetensors", "*.safetensors.index.json", "pytorch_model*.bin",
            "pytorch_model*.bin.index.json", "adapter_model*.bin", "config.json",
            "generation_config.json", "adapter_config.json", "tokenizer*.json", "special_tokens_map.json", "added_tokens.json", "chat_template*.jinja",
            "vocab.json", "merges.txt", "*.model", "huggingface-revision.txt",
            "args.json", "training_args.bin", "trainer_state.json", "optimizer*.pt", "optimizer*.bin",
            "scheduler*.pt", "checkpoint.json", "training_state.pt", "*_optim_states.pt", "*_model_states.pt", "rng_state*.pth", "scaler.pt",
        )
        paths = sorted({path for pattern in patterns for path in source.rglob(pattern) if path.is_file()})

    hashed = []
    for path in sorted(paths):
        if source.is_dir() and not path.resolve().is_relative_to(source):
            raise ValueError(f"{path} points outside its input directory; export a local model with self-contained files")
        before = path.stat()
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"input changed while being fingerprinted: {path}")
        name = path.relative_to(source).as_posix() if source.is_dir() else source.name
        hashed.append({"name": name, "bytes": after.st_size, "sha256": digest})
    return {"source": str(source), "target": mount.target, "files": hashed}


def _source_digest():
    digest = hashlib.sha256()
    files = list((ROOT / "recipes").glob("*.json"))
    files.extend((ROOT / "swift_training").glob("continual_*.py"))
    for path in sorted(files):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(bytes(1))
        digest.update(path.read_bytes())
        digest.update(bytes(1))
    return digest.hexdigest()


@contextmanager
def _sample_gpu_memory(plan, output, benchmark):
    if not benchmark or not plan.cards:
        yield
        return
    with (output / "gpu-usage.csv").open("w", encoding="utf-8") as stream:
        monitor = subprocess.Popen([
            "stdbuf", "-oL", "nvidia-smi", "-i", ",".join(map(str, plan.cards)),
            "--query-gpu=timestamp,index,memory.used", "--format=csv,noheader,nounits", "--loop-ms=200",
        ], stdout=stream)
        try:
            yield
        finally:
            if monitor.poll() is None:
                monitor.terminate()
            monitor.wait()


def run(plan, output, cache, benchmark):
    os.umask(0o027)
    devices = _gpu_inventory(plan) if plan.cards else []
    image_id = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", plan.image],
                                       text=True).strip()
    fingerprints = [_fingerprint(mount) for mount in plan.mounts
                    if mount.target != "/workspace/swift_training"]
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    cache = cache.expanduser().resolve()
    for name in ("home", "hf", "tmp"):
        (cache / name).mkdir(parents=True, exist_ok=True)
    mounted = [*plan.mounts,
               Mount(output, "/run", False), Mount(cache, "/cache", False)]
    devices_arg = ",".join(map(str, plan.cards))
    container_name = "swift-training-" + hashlib.sha256(str(output).encode()).hexdigest()[:16]
    command = ["docker", "run", "--rm", "--init", "--name", container_name, "--shm-size", "2g",
               "--user", f"{os.getuid()}:{os.getgid()}", "--workdir", "/workspace"]
    if devices:
        command.extend(("--gpus", f'"device={devices_arg}"'))
    if plan.name == "gpt2-continual":
        command.extend(("--network", "none"))
    environment = {"CUDA_VISIBLE_DEVICES": ",".join(value["uuid"] for value in devices),
                   "HOME": "/cache/home", "HF_HOME": "/cache/hf", "XDG_CACHE_HOME": "/cache",
                   "TMPDIR": "/cache/tmp", "OMP_NUM_THREADS": "2", "PYTHONUNBUFFERED": "1",
                   "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false",
                   "SWIFT_TRAINING_SYNC_STEPS": str(int(benchmark))}
    if plan.profile == "cuda":
        environment["TORCH_DISABLE_NATIVE_JIT"] = "1"
    if plan.name == "gpt2-continual":
        environment["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if plan.offline:
        environment.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    if plan.distributed:
        environment["NPROC_PER_NODE"] = str(len(plan.cards))
    for key, value in environment.items():
        command.extend(("--env", f"{key}={value}"))
    for mount in mounted:
        command.extend(("--mount", mount.docker()))
    command.extend((image_id, *plan.swift))

    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "status": "running", "container": container_name, "image_id": image_id, "gpus": devices, "plan": asdict(plan),
        "docker_command": command, "inputs": fingerprints,
        "project_sha256": _source_digest(),
    }
    path = output / "run.json"
    _write_manifest(path, manifest)
    print(f"Run directory: {output}\n{shlex.join(command)}", flush=True)
    status = 1
    try:
        with _sample_gpu_memory(plan, output, benchmark), (output / "train.log").open("w", encoding="utf-8") as log:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors="replace", bufsize=1) as process:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                status = process.wait()
    except KeyboardInterrupt:
        status = 130
        subprocess.run(["docker", "stop", "--time", "15", container_name],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    finally:
        manifest.update(status="completed" if status == 0 else "interrupted" if status == 130 else "failed",
                        exit_code=status, finished_at=datetime.now(timezone.utc).isoformat())
        _write_manifest(path, manifest)
    return status
