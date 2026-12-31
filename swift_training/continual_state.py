"""Publish and restore atomic checkpoints at completed continual days."""

import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import torch


def write_json(path, value):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    staged.replace(path)


def make_identity(args, snapshot):
    manifest = json.loads((args.output.parent / "run.json").read_text(encoding="utf-8"))
    model_inputs = {item["target"]: item["files"] for item in manifest["inputs"]
                    if item["target"] in ("/inputs/model", "/inputs/tokenizer")}
    if args.expected_weights_sha256 is not None:
        weights = {item["name"]: item["sha256"] for item in model_inputs["/inputs/model"]}
        if weights.get("model.safetensors") != args.expected_weights_sha256:
            raise ValueError("GPT-2 weights digest does not match the recorded Hugging Face revision")
    return {
        "arm": args.arm, "seed": args.seed, "micro_batch": args.micro_batch, "device": args.device,
        "gpu": [item["uuid"] for item in manifest["gpus"]],
        "image_id": manifest["image_id"], "project_sha256": manifest["project_sha256"],
        "model_inputs": model_inputs, "snapshot": snapshot,
    }


def save_checkpoint(parent, identity, model, optimizer, ema, history, step):
    day = history[-1]["day"]
    parent.mkdir(parents=True, exist_ok=True)
    output = parent / f"day-{day:04d}"
    meta = {"version": 1, "identity": identity, "completed_day": day, "step": step, "history": history}
    device = next(model.parameters()).device
    state = {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "ema": ema.state_dict() if ema is not None else None,
        "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    with TemporaryDirectory(prefix=f".day-{day:04d}-", dir=parent) as work:
        staged = Path(work) / "checkpoint"
        staged.mkdir()
        torch.save(state, staged / "training_state.pt")
        write_json(staged / "checkpoint.json", meta)
        staged.rename(output)
    return output


def read_checkpoint(path, identity, days):
    meta = json.loads((path / "checkpoint.json").read_text(encoding="utf-8"))
    if meta["version"] != 1:
        raise ValueError("unsupported continual checkpoint version")
    differences = sorted(key for key in identity if identity[key] != meta["identity"].get(key))
    if "project_sha256" in differences:
        # Accept only exact pairs reviewed to use the same training and checkpoint semantics.
        approvals = Path(__file__).with_name("continual_resume_compatibility.json")
        compatible = json.loads(approvals.read_text(encoding="utf-8")) if approvals.is_file() else {}
        previous = meta["identity"].get("project_sha256")
        if previous in compatible.get(identity["project_sha256"], []):
            differences.remove("project_sha256")
    if differences:
        raise ValueError(f"incompatible continual checkpoint: {', '.join(differences)}")
    day = meta["completed_day"]
    if not 0 < day <= days or [entry["day"] for entry in meta["history"]] != list(range(1, day + 1)):
        raise ValueError("continual checkpoint has a noncontiguous day history or invalid target day")
    if meta["step"] != sum(entry["text_steps"] + entry["dream_steps"] for entry in meta["history"]):
        raise ValueError("continual checkpoint step count does not match its day history")
    return meta


def restore_checkpoint(path, model, optimizer, ema):
    state = torch.load(path / "training_state.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if ema is not None:
        ema.load_state_dict(state["ema"])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], next(model.parameters()).device)
