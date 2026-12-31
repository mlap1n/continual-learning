"""Launch Run 30 training and scoring in the pinned Docker runtime."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

from .__main__ import gpu_ids
from .launch import DEFAULT_IMAGE, Mount, ROOT

CODE = ROOT / "experiments/run30"
MANIFEST = CODE / "benchmark/manifest.json"
RUNTIME = CODE / "replay_runtime.py"
DIALOGUES_SHA = "b30ec16d51e431818dc684adafeab5fbf600ac05dac65246f0826cc39544b53c"
EXPERTS = ("six", "shared_head", "shared_all", "shared_ffn")
CASES = (
    "medium-free", "medium-nodream", "medium-clean", "medium-noisy",
    "xl-nodream", "xl-six", "xl-shared-head", "xl-shared-all", "xl-shared-ffn",
)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def benchmark_path(directory):
    manifest = read(MANIFEST)
    return checked(directory / "windows.pt", manifest["windows_file_sha256"])


def bind_command(image, cards, memory, mounts, script, workdir, output):
    if any(card < 0 for card in cards) or len(cards) != len(set(cards)):
        raise ValueError("GPU indices must be distinct and nonnegative")
    name = "continual-" + hashlib.sha256(str(output).encode()).hexdigest()[:16]
    command = [
        "docker", "run", "--rm", "--init", "--name", name, "--network=none",
        "--memory", memory, "--memory-swap", memory, "--shm-size=1g",
        "--user", f"{os.getuid()}:{os.getgid()}", "--workdir", workdir,
    ]
    if cards:
        ids = ",".join(map(str, cards))
        command.extend(("--gpus", f'"device={ids}"'))
    for env in (
        "TORCH_DISABLE_NATIVE_JIT=1", "HOME=/tmp", "HF_HOME=/tmp/hf", "HF_HUB_OFFLINE=1", "HF_DATASETS_OFFLINE=1",
        "TRANSFORMERS_OFFLINE=1", "TOKENIZERS_PARALLELISM=false", "OMP_NUM_THREADS=1",
        "MKL_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "CUDA_DEVICE_ORDER=PCI_BUS_ID",
        "PYTHONDONTWRITEBYTECODE=1", "NCCL_DEBUG=WARN", "NCCL_SOCKET_IFNAME=lo",
        "PYTHONPATH=/app:/code:/out",
    ):
        command.extend(("--env", env))
    for mount in mounts:
        command.extend(("--mount", mount.docker()))
    return [*command, image, *script], name


def pin_gpu_order(command, cards):
    if not cards:
        return command
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
        text=True,
    )
    devices = {int(index): uuid for index, uuid in (line.strip().split(", ") for line in output.splitlines())}
    if not set(cards) <= devices.keys():
        raise ValueError(f"GPU indices {cards} are not available")
    visible = ",".join(devices[index] for index in cards)
    pos = command.index("--gpus")
    return [*command[:pos], "--gpus", f'"device={visible}"',
            "--env", f"CUDA_VISIBLE_DEVICES={visible}", *command[pos + 2:]]


def launch(command, name, output, repeat=False):
    started = time.time()
    status_file = output / "status.json"

    def record(state, **fields):
        pending = status_file.with_suffix(".pending")
        payload = dict(state=state, container=name, start_epoch=started, **fields)
        pending.write_text(json.dumps(payload, indent=2) + "\n")
        pending.replace(status_file)

    status = 1
    try:
        record("running")
        with (output / "console.log").open("a", encoding="utf-8") as log:
            while True:
                with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, errors="replace", bufsize=1) as process:
                    for line in process.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()
                    status = process.wait()
                if status != 75 or not repeat:
                    return status
                repeat = False
    except KeyboardInterrupt:
        status = 130
        subprocess.run(["docker", "stop", "--time", "15", name], check=False)
        return status
    finally:
        state = "completed" if status == 0 else "interrupted" if status == 130 else "failed"
        record(state, exit_code=status, wall_seconds=time.time() - started)


def input_dir(args, name):
    return getattr(args, name).expanduser().resolve()


def layer_sources(layers):
    return {
        path.name: path.read_bytes()
        for directory in layers
        for path in directory.iterdir()
        if path.is_file() and (path.suffix == ".py" or path.name == "clean-input-hashes.json")
        and not path.name.startswith("test_")
    }


def training_plan(args):
    size, mode = args.case.split("-", 1)
    mode = mode.replace("-", "_")
    out = args.out.resolve()
    model = input_dir(args, "models") / f"gpt2-{size}"
    reference = input_dir(args, "reference")
    mounts = [Mount(model, "/model"), Mount(reference, "/reference")]
    parent = None
    if mode in ("clean", "noisy"):
        if args.parent is None:
            raise ValueError(f"{args.case} requires --parent with a compatible full checkpoint")
        parent = args.parent.resolve()
        mounts.append(Mount(parent, "/parent" if mode == "clean" else "/day38"))
    elif args.parent is not None:
        raise ValueError("--parent is only valid for a Medium continuation")

    if size == "medium":
        base = CODE / "medium"
        folders = [base / "common"]
        if parent:
            folders.append(base / "continuation")
        sources = layer_sources([*folders, base / mode])
        if not parent:
            baseline = base / "common" / "verified-baseline.json"
            sources[baseline.name] = baseline.read_bytes()
        work = "/out"
        script = ["python", "-Bu", "/out/worker.py"]
    elif mode == "nodream":
        sources = layer_sources([CODE / "xl_nodream"])
        work = "/out"
        mounts.append(Mount(CODE / "fixed_moe", "/code"))
        script = ["torchrun", "--nnodes=1", "--master-addr=127.0.0.1", "--master-port=29500",
                  "--nproc-per-node=3", "/out/production.py"]
    else:
        base = CODE / "xl_experts"
        sources = layer_sources([base / "common", base / mode])
        work = "/app"
        mounts.append(Mount(out / "code", "/app"))
        script = ["python", "-Bu", "/app/train.py", "--arm", "adaptive", "--seed", "0", "--days", "38",
                  "--half-uniform-dreams", "--base-dreams", "--base-lora"]
        if args.probe:
            script.append("--probe")

    sources[RUNTIME.name] = RUNTIME.read_bytes()
    if args.target_day is not None:
        allowed = (1,) if args.case in ("medium-free", "medium-nodream") else (75, 76) if parent else ()
        if args.target_day not in allowed:
            raise ValueError("Day 1 is for Medium full weights, days 75 and 76 require a continuation")
    if args.probe and mode not in EXPERTS:
        raise ValueError("--probe is only available for the XL adapter profiles")
    if size == "xl":
        audit = input_dir(args, "benchmark")
        mounts.extend((Mount(audit / "windows.pt", "/audit/windows.pt"),
                       Mount(MANIFEST, "/audit/selection.json")))
    mounts.append(Mount(out, "/out" if work == "/out" else "/output", False))
    cards = args.gpus or ((0, 1, 2) if size == "xl" and mode == "nodream" else (0, 1, 2, 3))
    expected = 3 if size == "xl" and mode == "nodream" else 4
    if len(cards) != expected:
        raise ValueError(f"{args.case} requires {expected} GPUs")
    command, name = bind_command(args.image, cards, "18g" if size == "xl" else "16g",
                                 mounts, script, work, out)
    return command, name, sources, parent, out, work


def train(args):
    command, name, sources, parent, out, work = training_plan(args)
    if args.plan:
        print(shlex.join(command))
        return 0
    size, mode = args.case.split("-", 1)
    reference = input_dir(args, "reference")
    if size == "xl":
        benchmark_path(input_dir(args, "benchmark"))
    model = input_dir(args, "models") / f"gpt2-{size}"
    if not (model / "model.safetensors").is_file():
        raise ValueError(f"Missing GPT-2 weights in {model}")
    days = args.target_day or {"clean": 76, "noisy": 75}.get(mode, 38)
    protocol = dict(seed=0, days=days, case=args.case, probe=args.probe)
    if parent:
        parent_metadata = read(parent / "checkpoint.json")
        allowed = (38, 39, 54) if mode == "clean" else (38,)
        if parent_metadata["day"] not in allowed:
            raise ValueError(f"{args.case} requires a parent from day {allowed}")
        if out == parent or out.is_relative_to(parent):
            raise ValueError("Output must be separate from the parent checkpoint")
        protocol["parent_checkpoint_sha256"] = sha(parent / "last.pt")
        sources["dialogues.json"] = checked(args.dialogues.resolve(), DIALOGUES_SHA).read_bytes()
    protocol["code_sha256"] = {
        file: hashlib.sha256(contents).hexdigest() for file, contents in sorted(sources.items())
    }
    protocol["image_id"] = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", args.image], text=True,
    ).strip()
    protocol["cards"] = list(args.gpus or ((0, 1, 2) if args.case == "xl-nodream" else (0, 1, 2, 3)))
    if args.case == "xl-nodream":
        protocol["learning_rate"] = 3e-6
        protocol["checkpoint_interval_days"] = 4
        protocol["fresh_eval_counts"] = {
            key: value["windows"] for key, value in read(MANIFEST)["fresh"].items()
        }
    command = pin_gpu_order(command, protocol["cards"])
    protocol["model"] = str(model)
    protocol["reference"] = str(reference)
    if size == "medium" or mode != "nodream":
        protocol["diagnostics_sha256"] = sha(reference / "run30_gpt2medium/samples.pt")
    manifest = out / "protocol.json"
    code_out = out if work == "/out" else out / "code"
    if args.resume:
        saved = read(manifest)
        protocol["deadline_epoch"] = saved["deadline_epoch"]
        if saved != protocol:
            raise ValueError("Resume requires the original case, input paths, image, layout and code")
        for file, expected in protocol["code_sha256"].items():
            checked(code_out / file, expected)
    else:
        out.mkdir(parents=True, exist_ok=False)
        code_out.mkdir(exist_ok=True)
        for file, contents in sources.items():
            (code_out / file).write_bytes(contents)
        # The historical nodream worker expects an absolute forecast deadline.
        protocol["deadline_epoch"] = time.time() + args.hours * 3600 if args.hours else 2**53 - 1
        manifest.write_text(json.dumps(protocol, indent=2) + "\n")
    print(shlex.join(command), flush=True)
    return launch(command, name, out, repeat=args.case in ("medium-free", "medium-nodream"))


def score(args):
    out = args.out.resolve()
    checkpoint = args.checkpoint.resolve()
    mounts = [
        Mount(checkpoint, "/checkpoint"),
        Mount(input_dir(args, "benchmark") / "windows.pt", "/audit/windows.pt"),
        Mount(MANIFEST, "/audit/manifest.json"),
        Mount(CODE / "benchmark", "/app"),
        Mount(out, "/output", False),
    ]
    script = ["python", "-Bu", "/app/score.py", "--device", "cpu" if args.cpu else "cuda:0"]
    if args.smoke:
        script.append("--smoke")
    if args.format != "hf":
        if args.model is None:
            raise ValueError("--model is required to score an adapter checkpoint")
        mounts.append(Mount(args.model.resolve(), "/model"))
        sources = {}
        if args.format not in ("medium-state", "peft"):
            variant = args.format.removeprefix("xl-").replace("-", "_")
            code = CODE / "xl_experts"
            sources = (layer_sources([code / "common", code / variant])
                       if variant in EXPERTS else layer_sources([CODE / "fixed_moe"]))
            sources[RUNTIME.name] = RUNTIME.read_bytes()
            mounts.append(Mount(out / "code", "/code"))
        script.extend(("--format", args.format))
    else:
        sources = {}
    cards = () if args.cpu else (args.gpu,)
    command, name = bind_command(args.image, cards, "18g", mounts, script, "/app", out)
    if args.plan:
        print(shlex.join(command))
        return 0
    benchmark_path(input_dir(args, "benchmark"))
    if not checkpoint.exists():
        raise ValueError(f"Checkpoint does not exist: {checkpoint}")
    out.mkdir(parents=True, exist_ok=False)
    if sources:
        (out / "code").mkdir()
        for filename, payload in sources.items():
            (out / "code" / filename).write_bytes(payload)
    return launch(pin_gpu_order(command, cards), name, out)


def prepare_stream(args):
    from .run30_data import stream_files
    data = args.data.resolve()
    out = args.out.resolve()
    model = input_dir(args, "models") / "gpt2-medium"
    mounts = [Mount(model, "/model"), Mount(data / "streams", "/streams"),
              Mount(data / "external", "/external"), Mount(CODE, "/app"), Mount(out, "/output", False)]
    command, name = bind_command(args.image, (args.gpu,), "8g", mounts,
                                 ["python", "-Bu", "/app/build_stream.py"], "/app", out)
    if args.plan:
        print(shlex.join(command))
        return 0
    sources = read(CODE / "sources.json")
    for path, _, digest in stream_files(data):
        checked(path, digest)
    for key in ("web", "pile"):
        item = read(MANIFEST)["external_sources"][key]
        checked(data / "external" / item["file"], item["sha256"])
    for filename, digest in sources["models"]["medium"]["files"].items():
        checked(model / filename, digest)
    out.mkdir(parents=True, exist_ok=False)
    status = launch(command, name, out)
    if status == 0:
        for path, item in sources["reference"].items():
            checked(out / path, item["sha256"])
    return status


def prepare(args):
    out = args.out.resolve()
    reference = input_dir(args, "reference")
    model = input_dir(args, "models") / "gpt2-medium"
    mounts = [
        Mount(model, "/model"), Mount(reference, "/reference"),
        Mount(RUNTIME, "/runtime/replay_runtime.py"),
        Mount(args.sources.resolve(), "/snapshot"), Mount(args.external.resolve(), "/external"),
        Mount(CODE / "benchmark", "/app"), Mount(CODE / "fixed_moe", "/code"),
        Mount(out, "/output", False),
    ]
    script = ["env", "PYTHONPATH=/app:/code:/runtime", "python", "-Bu", "/app/prepare.py"]
    command, name = bind_command(args.image, (), "8g", mounts, script, "/app", out)
    if args.plan:
        print(shlex.join(command))
        return 0
    out.mkdir(parents=True, exist_ok=False)
    return launch(command, name, out)


def add_path(parser, name, fallback):
    parser.add_argument("--" + name, type=Path, default=Path(os.environ.get("CL_" + name.upper(), fallback)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    training = commands.add_parser("train", help="Run the historical training schedule")
    training.add_argument("case", choices=CASES)
    training.add_argument("--parent", type=Path)
    training.add_argument("--resume", action="store_true")
    training.add_argument("--probe", action="store_true")
    training.add_argument("--target-day", type=int, choices=(1, 75, 76))
    training.add_argument("--gpus", type=gpu_ids)
    training.add_argument("--hours", type=float, help="Optional deadline for Medium nodream admission")
    for option, path in (("reference", ROOT / "data/reference"), ("models", ROOT / "models"),
                         ("dialogues", CODE / "medium/continuation/dialogues.json")):
        add_path(training, option, path)
    scoring = commands.add_parser("score", help="Score a frozen checkpoint on the independent benchmark")
    scoring.add_argument("--checkpoint", type=Path, required=True)
    scoring.add_argument("--format", choices=("hf", "peft", "medium-state", "medium-head", *(c for c in CASES if c.startswith("xl-") and c != "xl-nodream")), default="hf")
    scoring.add_argument("--model", type=Path, help="Frozen base for an adapter")
    scoring.add_argument("--gpu", type=int, default=0)
    scoring.add_argument("--cpu", action="store_true")
    scoring.add_argument("--smoke", action="store_true", help="Score one window per set to verify the pipeline")
    preparing = commands.add_parser("prepare-benchmark", help="Rebuild the benchmark from source snapshots")
    preparing.add_argument("--sources", type=Path, required=True)
    preparing.add_argument("--external", type=Path, required=True)
    add_path(preparing, "models", ROOT / "models")
    add_path(preparing, "reference", ROOT / "data/reference")
    fetching = commands.add_parser("fetch-data", help="Download model, training and benchmark sources")
    fetching.add_argument("--out", type=Path, default=ROOT / "data")
    stream = commands.add_parser("prepare-stream", help="Build and verify ordered training windows")
    stream.add_argument("--gpu", type=int, default=0)
    add_path(stream, "data", ROOT / "data")
    add_path(stream, "models", ROOT / "data/models")
    fetching.add_argument("--models", nargs="*", choices=("medium", "large", "xl"), default=("medium",),
                          help="Model sizes to download; pass with no sizes to use existing weights")
    weights = commands.add_parser("fetch-models", help="Download the pinned GPT-2 weights from Hugging Face")
    weights.add_argument("--out", type=Path, default=ROOT / "data/models")
    weights.add_argument("--models", nargs="+", choices=("medium", "large", "xl"), default=("medium",))
    for sub in (training, scoring, preparing, stream):
        if sub not in (preparing, stream):
            add_path(sub, "benchmark", ROOT / "data/benchmark")
        sub.add_argument("--image", default=os.environ.get("CL_IMAGE", DEFAULT_IMAGE))
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--plan", action="store_true", help="Print Docker argv without starting the run")
    check = commands.add_parser("check-data", help="Verify the pinned benchmark file")
    add_path(check, "benchmark", ROOT / "data/benchmark")
    args = parser.parse_args()
    try:
        if args.action == "fetch-data":
            from .run30_data import fetch
            fetch(args.out.resolve(), args.models)
            return 0
        if args.action == "prepare-stream":
            return prepare_stream(args)
        if args.action == "fetch-models":
            from .run30_data import fetch_models
            fetch_models(args.out.resolve(), args.models)
            return 0
        if args.action == "check-data":
            print(benchmark_path(input_dir(args, "benchmark")))
            return 0
        if args.action == "train":
            if args.hours is not None and (args.case != "medium-nodream" or not 0 < args.hours < float("inf")):
                raise ValueError("--hours requires medium-nodream and a positive, finite duration")
            return train(args)
        return prepare(args) if args.action == "prepare-benchmark" else score(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
