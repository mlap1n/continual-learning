"""Evaluate the pinned GPT-2 Medium base model on the historical Run 30 validation windows."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import math
import os
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

HERE = Path(__file__).resolve().parent
REFERENCE = Path(os.environ.get("CL_REFERENCE", HERE.parents[2] / "data/reference"))
sys.path.insert(0, str(HERE.parent / "swift-training/tools"))

from continual_run30 import BASELINE_TOL, CACHE, DIGESTS, MODEL_REVISION, compare_metrics, sha256, verified_source, write_json

WEIGHTS = "fc5a354a19255ad494f3d71549390baca1ccf61d1d822b9408971705c687c9cd"
DAY_ZERO_KEYS = {"code": "code_val", "german": "german_val", "dutch": "dutch_val",
                 "pubmed": "pubmed_val", "french": "french_val"}


def evaluation():
    source = HERE / "swift-source"
    namespace = {"torch": torch, "F": F}
    for name in ("next_tokens.py", "cross_entropy.py"):
        path = source / name
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)
    return namespace["ContinualTrainer"].cross_entropy


@torch.no_grad()
def self_drift(model, samples):
    total = 0.0
    predictions = 0
    for batch in samples.split(2):
        log_probs = model(batch[:, :-1], use_cache=False).logits.log_softmax(-1)
        kl = F.kl_div(log_probs, log_probs, log_target=True, reduction="none").sum(-1)
        total += kl.double().sum().item()
        predictions += kl.numel()
    if predictions != 64 * 256 or not math.isfinite(total):
        raise ValueError("Invalid coverage or value of the day 0 original-sample KL")
    return total / predictions


def run(model_path, threads):
    start = datetime.now(timezone.utc)
    wall_start = perf_counter()
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)

    if (model_path / "huggingface-revision.txt").read_text().strip() != MODEL_REVISION:
        raise ValueError("Model revision does not match the swift-training pin")
    if sha256(model_path / "model.safetensors") != WEIGHTS:
        raise ValueError("Incorrect GPT-2 Medium weights")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    if (len(tokenizer), tokenizer.eos_token_id) != (50257, 50256):
        raise ValueError("Tokenizer shape differs from the protocol")
    cache_path = verified_source(REFERENCE, CACHE)
    cache = torch.load(cache_path, map_location="cpu", weights_only=True, mmap=True)
    cache["samples"] = torch.load(cache_path.with_name("samples.pt"), map_location="cpu", weights_only=True)
    if cache["samples_of"] != "gpt2-medium" or tuple(cache["samples"].shape) != (512, 257):
        raise ValueError("Wrong reference sample pool")
    if len(cache["val"]) != 8 or any(tuple(t.shape) != (128, 257) for t in cache["val"].values()):
        raise ValueError("Expected eight historical evaluation sets with 128 windows")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, use_safetensors=True, trust_remote_code=False,
        dtype=torch.float32, attn_implementation="sdpa",
    ).eval()
    if model.device.type != "cpu" or model.dtype != torch.float32:
        raise ValueError("Expected CPU FP32 inference")
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
    print(f"Loaded {model.num_parameters():,} parameters, {threads} CPU threads", flush=True)

    cross_entropy = evaluation()
    evaluator = SimpleNamespace(model=model, device=torch.device("cpu"), micro_batch=2)
    baseline = json.loads((HERE.parent / "medium/common/verified-baseline.json").read_bytes())
    historical = {"ce": {DAY_ZERO_KEYS.get(k, k): v["ce"] for k, v in baseline.items()}, "drift": 0.0}
    ce, durations = {}, {}
    with torch.inference_mode():
        for name, windows in cache["val"].items():
            tick = perf_counter()
            key = DAY_ZERO_KEYS.get(name, name)
            value = cross_entropy(evaluator, windows)
            ce[key] = value
            durations[key] = perf_counter() - tick
            ref = historical["ce"][key]
            print(f"{key:12} {value:.8f} reference {ref:.8f} delta {value - ref:+.8f} in {durations[key]:.1f}s", flush=True)
        tick = perf_counter()
        drift = self_drift(model, cache["samples"][:64])
        durations["kl"] = perf_counter() - tick

    compared = compare_metrics(ce, drift, historical, BASELINE_TOL)
    tokenizer_files = {item: sha256(model_path / item) for item in (
        "config.json", "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json",
    )}
    return {"day": 0, "device": "cpu", "dtype": "float32", "attn": "sdpa", "threads": threads,
            "micro_batch": 2, "optimizer_steps": 0, "val_windows_total": 1024, "ce_predictions": 1024 * 256,
            "drift_predictions": 64 * 256, "comparison": compared,
            "max_abs_ce_delta": max(abs(row["delta"]) for row in compared["ce"].values()),
            "seconds": durations, "wall_seconds": perf_counter() - wall_start,
            "started_at": start.isoformat(), "finished_at": datetime.now(timezone.utc).isoformat(),
            "torch": torch.__version__, "transformers": transformers_version,
            "model_revision": MODEL_REVISION, "model_sha256": WEIGHTS, "tokenizer_files_sha256": tokenizer_files,
            "cache_sha256": DIGESTS[CACHE], "reference": "GPT-2-Medium FP32 day zero",
            "swift_method_sha256": sha256(HERE / "swift-source/cross_entropy.py")}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", type=Path, default=HERE / "day0-cpu.json")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"report already exists: {args.out}")
    result = run(args.model, args.threads)
    write_json(args.out, result)
    print(f"Day 0 max CE delta {result['max_abs_ce_delta']:.8f}; within tolerance {result['comparison']['within']}.",
          flush=True)
