"""Prepare and verify GPT-2 Medium days 0 and 1 using the archived Run 30 cache."""

from argparse import ArgumentParser
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
import subprocess
import sys

PROTOCOL_ID = "gpt2-medium-run30-historical-v1"
MODEL_REVISION = "6dcaa7a952f72f9298047fd5137cd6e4f05f41da"
IMAGE = "sha256:d60553206a1a3033762c56be59c54a852f15f8f29c502171ceec14ea026d8aad"
CACHE = "run30_gpt2medium/data30_gpt2-medium_T256.pt"
REFERENCE_FILES = {
    "finetune_free": "run30_gpt2medium/results30.json",
    "finetune_nodream": "run30_gpt2medium/results30.json",
    "day_whole_morning_evening_once": "run31_gpt2medium/results31.json",
}
DIGESTS = {
    CACHE: "20e903bceabe9c281cb155253b91712bda9495c9cb872b78fd1f41998b59a4c2",
    "run30_gpt2medium/results30.json": "fa5ad996473c8756edb98e019b0ac100984c55b3e8cddba319070d087f40757c",
    "run31_gpt2medium/results31.json": "1918b510d0af8103235629e60d905525a7b90d26bbfb1a53df4d101090c6081e",
}
DOMAINS = ("code", "german", "dutch", "pubmed", "french")
EVAL_KEYS = {*(f"{name}_val" for name in DOMAINS), "web", "c4", "pile"}
BASELINE_TOL = 0.001
DAY_ONE_TOL = 0.002


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verified_source(reference, name):
    path = reference / name
    if sha256(path) != DIGESTS[name]:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    return path


def reference_days(reference, arm, seed):
    name = REFERENCE_FILES[arm]
    history = read_json(verified_source(reference, name))[arm][str(seed)]
    if [row["night"] for row in history] != list(range(39)):
        raise ValueError(f"{name} contains an incomplete history for {arm}, seed {seed}")
    return [
        {"ce": {f"{key}_val" if key in DOMAINS else key: values["ce"]
                for key, values in row["eval"].items()}, "drift": row["drift"]}
        for row in history[:2]
    ]


def compare_metrics(actual_ce, drift, reference, tolerance):
    if set(actual_ce) != EVAL_KEYS or set(reference["ce"]) != EVAL_KEYS:
        raise ValueError("The eight Run 30 CE sets are required")

    def comparison(actual, expected):
        if not math.isfinite(actual) or not math.isfinite(expected):
            raise ValueError("CE and drift must be finite")
        delta = actual - expected
        return {"actual": actual, "reference": expected, "delta": delta,
                "within": abs(delta) <= tolerance}

    ce = {key: comparison(actual_ce[key], value) for key, value in reference["ce"].items()}
    kl = comparison(drift, reference["drift"])
    return {"tolerance": tolerance, "within": kl["within"] and all(row["within"] for row in ce.values()),
            "ce": ce, "kl_base_to_learner_257": kl}


def cache_inputs(cache, train, held, classifier):
    if cache["samples_of"] != "gpt2-medium" or len(cache["samples"]) != 512:
        raise ValueError("Expected original GPT-2 Medium samples")
    sets = {name: cache["train"][name] for name in train}
    sets.update({key: cache["val"][key.removesuffix("_val")] for key in held})
    sets.update({name: cache[name] for name in classifier})
    for key, size in (train | held | classifier).items():
        rows = sets[key]
        if len(rows) != size or any(len(row) != 257 for row in rows):
            raise ValueError(f"{key} must contain {size} windows of 257 tokens")
    samples = cache["samples"][:64]
    if any(len(row) != 257 for row in samples):
        raise ValueError("Original drift windows must contain 257 tokens")
    return sets, samples


def write_windows(path, rows):
    with path.open("wb") as stream:
        for row in rows:
            ids = row.tolist() if hasattr(row, "tolist") else row
            stream.write(json.dumps({"input_ids": ids}, separators=(",", ":")).encode("ascii") + b"\n")
    return {"sha256": sha256(path), "rows": len(rows)}


def prepare(reference, out, base_protocol, read_cache):
    from swift_training.continual_data import _expected_counts, protocol_digest

    protocol = read_json(base_protocol)
    if (protocol["id"], protocol["window_tokens"], protocol["optimizer"]["learning_rate"]) != (
            "gpt2-rebuild-20261127-v1", 257, 3e-5):
        raise ValueError("Expected the CL-05 base protocol")
    train, held, classifier = _expected_counts(protocol)
    if set(held) != EVAL_KEYS or sum(train.values()) != 24320:
        raise ValueError("The current runner protocol has a different stream")
    protocol["id"] = PROTOCOL_ID
    protocol["source_cache"] = {"sha256": DIGESTS[CACHE], "run": 30, "drift_windows": 64,
                                "validation_windows_with_train_32gram": {"code": 14, "french": 1}}
    cache = read_cache(verified_source(reference, CACHE))
    if "samples" not in cache:
        cache["samples"] = read_cache((reference / CACHE).with_name("samples.pt"))
    sets, samples = cache_inputs(cache, train, held, classifier)

    out.mkdir()
    files = {key: write_windows(out / f"{key}.jsonl", rows) for key, rows in sets.items()}
    drift = write_windows(out / "historical-drift.jsonl", samples)
    manifest = {"protocol_id": PROTOCOL_ID, "protocol_sha256": protocol_digest(protocol), "windows": files,
                "historical_drift": drift, "source_cache": protocol["source_cache"]}
    write_json(out / "protocol.json", protocol)
    write_json(out / "manifest.json", manifest)
    return manifest


def checked_day(report, args, manifest):
    identity = report["identity"]
    if (identity["arm"], identity["seed"], identity["micro_batch"], identity["snapshot"]) != (
            args.arm, args.seed, 2, manifest):
        raise ValueError("Run identity differs from the planned historical check")
    days = report["days"]
    if report["resumed_from_day"] != 0 or [day["day"] for day in days] != [1]:
        raise ValueError("Expected exactly day 1 from the base model")
    day = days[0]
    steps = (114, 0) if args.arm == "finetune_nodream" else (114, 274)
    if (day["text_steps"], day["dream_steps"]) != steps:
        raise ValueError(f"Expected step budget {steps}")
    if sum(pool["count"] for pool in day["pools"]) != (2048 if steps[1] else 0):
        raise ValueError("Dream pool budget differs from Run 30")
    if args.arm == "day_whole_morning_evening_once" and set(day["probes"]) != {
            "0", "0.25", "0.5", "0.75", "before_evening", "1"}:
        raise ValueError("D-once probe points differ from the CL-05 protocol")
    return day


def recorded_samples(snapshot, manifest):
    path = snapshot / "historical-drift.jsonl"
    if sha256(path) != manifest["historical_drift"]["sha256"]:
        raise ValueError("Historical drift file digest changed")
    result = [json.loads(line)["input_ids"] for line in path.read_bytes().splitlines()]
    if len(result) != 64 or any(len(row) != 257 for row in result):
        raise ValueError("Expected the first 64 original drift windows of 257 tokens")
    return result


def check_model(model):
    from swift_training.launch import recipe

    revision = (model / "huggingface-revision.txt").read_text(encoding="utf-8").strip()
    if revision != MODEL_REVISION:
        raise ValueError("Expected the pinned GPT-2 Medium checkpoint revision")
    if sha256(model / "model.safetensors") != recipe("gpt2-continual")["weights_sha256"][revision]:
        raise ValueError("Model weights are different from the CL-05 pin")


def measure(snapshot, model_path, export=None):
    from types import SimpleNamespace

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM
    from swift_training.continual_data import load_verified_snapshot
    from swift_training.continual_run import ContinualTrainer, load_model_and_tokenizer

    check_model(model_path)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")
    protocol = read_json(snapshot / "protocol.json")
    manifest, _, held = load_verified_snapshot(snapshot, protocol)
    windows = torch.tensor(recorded_samples(snapshot, manifest), dtype=torch.long)
    base, _ = load_model_and_tokenizer(SimpleNamespace(model=model_path, tokenizer=model_path), protocol, device)
    base = base.eval().to(device)
    if export is None:
        trainer = ContinualTrainer(base, None, protocol, device, 2)
        ce = {name: trainer.cross_entropy(torch.tensor(rows, dtype=torch.long)) for name, rows in held.items()}
        learner = base
    else:
        ce = None
        learner = AutoModelForCausalLM.from_pretrained(
            export, local_files_only=True, use_safetensors=True, trust_remote_code=False,
            dtype=torch.float32, attn_implementation="sdpa",
        ).eval().to(device)
    total = positions = 0
    with torch.no_grad():
        for rows in windows.split(2):
            inputs = rows[:, :-1].to(device)
            reference = base(inputs, use_cache=False).logits.log_softmax(-1)
            actual = reference if export is None else learner(inputs, use_cache=False).logits.log_softmax(-1)
            kl = F.kl_div(actual, reference, log_target=True, reduction="none").sum(-1)
            total += kl.double().sum().item()
            positions += kl.numel()
    if not math.isfinite(total) or positions != 64 * 256:
        raise ValueError("Historical KL has invalid coverage or a nonfinite value")
    return ce, max(0.0, total / positions)


def container_stage(stage, arm, seed):
    reference, out, model = Path("/reference"), Path("/work"), Path("/base-model")
    expected = reference_days(reference, arm, seed)
    snapshot = out / "dataset"

    if stage == "baseline":
        import torch

        prepare(reference, snapshot, Path("/workspace/recipes/gpt2-continual-v1.json"),
                lambda path: torch.load(path, map_location="cpu", weights_only=True, mmap=True))
        ce, kl = measure(snapshot, model)
        day_zero = compare_metrics(ce, kl, expected[0], BASELINE_TOL)
        write_json(out / "day-0.json", day_zero)
        return 0 if day_zero["within"] else 2

    manifest = read_json(snapshot / "manifest.json")
    run = out / "day-1"
    report = read_json(run / "output/report.json")
    from types import SimpleNamespace

    day = checked_day(report, SimpleNamespace(arm=arm, seed=seed), manifest)
    baseline_recheck = compare_metrics(report["baseline_held_out_ce_nats"], 0, expected[0], BASELINE_TOL)
    if not baseline_recheck["within"]:
        raise ValueError("The native training run started from a different baseline")
    run_state = read_json(run / "run.json")
    if run_state["status"] != "completed":
        raise ValueError("Native swift-training did not complete the one-day run")
    checkpoint = run / "output/checkpoints/day-0001"
    checkpoint_state = read_json(checkpoint / "checkpoint.json")
    if (checkpoint_state["completed_day"] != 1 or
            checkpoint_state["step"] != day["text_steps"] + day["dream_steps"] or
            not (checkpoint / "training_state.pt").is_file()):
        raise ValueError("Missing or inconsistent day 1 checkpoint")
    _, kl = measure(snapshot, model, run / "output/export")
    diagnostics = compare_metrics(day["held_out_ce_nats"], kl, expected[1], DAY_ONE_TOL)
    write_json(out / "comparison.json", {
        "arm": arm, "seed": seed, "baseline": read_json(out / "day-0.json"),
        "day_1": diagnostics, "text_steps": day["text_steps"], "dream_steps": day["dream_steps"],
        "dream_pool": day["pools"], "runner_drift_129": day["original_drift_kl"],
        "same_day_probes": day["probes"], "phase_wall_seconds": day["phase_wall_seconds"],
        "historical_reference": REFERENCE_FILES[arm], "checkpoint": "day-1/output/checkpoints/day-0001",
    })
    return 0 if diagnostics["within"] else 2


def mount(path, destination, read_only=True):
    return ["--mount", f"type=bind,src={path},dst={destination}" + (",readonly" if read_only else "")]


def run_check(args, run=subprocess.run):
    root = args.repo.resolve(strict=True)
    reference = args.reference.resolve(strict=True)
    model = args.model.resolve(strict=True)
    if not (root / "swift_training/continual_run.py").is_file() or not (
            root / "recipes/gpt2-continual-v1.json").is_file():
        raise ValueError("--repo must point to a swift-training checkout with the continual runner")
    verified_source(reference, CACHE)
    reference_days(reference, args.arm, args.seed)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    docker = ["docker", "run", "--rm", "--network", "none", "--gpus", f"device={args.gpu}",
              "--user", f"{os.getuid()}:{os.getgid()}", "--entrypoint", "python",
              "--env", "PYTHONPATH=/workspace", "--env", "HF_HUB_OFFLINE=1",
              "--env", "OMP_NUM_THREADS=2", "--env", "TOKENIZERS_PARALLELISM=false",
              "--env", "CUBLAS_WORKSPACE_CONFIG=:4096:8", "--env", "TORCH_DISABLE_NATIVE_JIT=1"]
    docker += mount(root / "swift_training", "/workspace/swift_training")
    docker += mount(root / "recipes", "/workspace/recipes")
    docker += mount(reference, "/reference")
    docker += mount(model, "/base-model")
    docker += mount(out, "/work", read_only=False)
    docker += mount(Path(__file__).resolve(), "/run30.py")
    docker += [args.image, "-B", "/run30.py", "_container", "--arm", args.arm, "--seed", str(args.seed)]
    run(docker + ["baseline"], check=True)
    if not read_json(out / "day-0.json")["within"]:
        raise ValueError("Day 0 is outside tolerance")
    if args.baseline_only:
        return 0

    dataset = out / "dataset"
    run([sys.executable, "-B", "-m", "swift_training", "run", "gpt2-continual",
         "--model", str(model), "--tokenizer", str(model), "--train", str(dataset),
         "--protocol", str(dataset / "protocol.json"), "--arm", args.arm, "--seed", str(args.seed),
         "--days", "1", "--micro-batch", "2", "--gpus", str(args.gpu), "--image", args.image,
         "--benchmark", "--out", str(out / "day-1")], cwd=root, check=True)
    run(docker + ["verify"], check=True)
    return 0


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="Run the baseline gate and one day in Docker")
    internal = sub.add_parser("_container", help="Docker entry point used by check")
    for command in (check, internal):
        command.add_argument("--arm", choices=REFERENCE_FILES, default="finetune_free")
        command.add_argument("--seed", type=int, choices=(0, 1), default=0)
    check.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    check.add_argument("--reference", type=Path, required=True)
    check.add_argument("--model", type=Path, required=True)
    check.add_argument("--out", type=Path, required=True)
    check.add_argument("--gpu", type=int, required=True, choices=(0, 1, 2, 3))
    check.add_argument("--image", default=IMAGE)
    check.add_argument("--baseline-only", action="store_true")
    internal.add_argument("stage", choices=("baseline", "verify"))
    args = parser.parse_args()

    try:
        if args.command == "_container":
            return container_stage(args.stage, args.arm, args.seed)
        return run_check(args)
    except subprocess.CalledProcessError as error:
        print(f"Check stopped with code {error.returncode}. See {args.out} for results.", file=sys.stderr)
        return error.returncode
    except (OSError, ValueError, KeyError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
