"""Audit retained checkpoint states and compare the final export with day 38."""

import json
from pathlib import Path

from safetensors import safe_open
import torch

ROOT = Path("/matrix")


def read(path):
    return json.loads(path.read_text())


def audit(run):
    output = run / "output"
    day38 = output / "checkpoints/day-0038"
    export = output / "export"
    report = read(output / "report.json")
    info = read(day38 / "checkpoint.json")
    assert info["completed_day"] == 38 and info["history"] == report["days"]
    state = torch.load(day38 / "training_state.pt", map_location="cpu", weights_only=True, mmap=True)
    optimizer = state["optimizer"]["state"]
    assert optimizer and all(item["step"].item() == info["step"] for item in optimizer.values())
    assert all(item["exp_avg"].shape == item["exp_avg_sq"].shape for item in optimizer.values())
    assert state["torch_rng"].numel() and state["cuda_rng"].numel() and state["python_rng"]
    weights = state["model"]
    assert torch.equal(weights["lm_head.weight"], weights["transformer.wte.weight"])
    with safe_open(export / "model.safetensors", framework="pt", device="cpu") as archive:
        keys = set(archive.keys())
        assert set(weights) == keys | {"lm_head.weight"}
        assert all(weights[key].dtype == torch.float32 and torch.equal(weights[key], archive.get_tensor(key))
                   for key in keys)
    return {"path": str(run.relative_to(ROOT)), "checkpoint_day": 38, "adam_steps": info["step"],
            "retained_days": sorted(p.name for p in (output / "checkpoints").glob("day-*")),
            "export_weights_bytes": (export / "model.safetensors").stat().st_size}


if __name__ == "__main__":
    torch.set_num_threads(1)
    for cases in read(ROOT / "matrix.json")["lanes"].values():
        for arm, seed in cases:
            folder = ROOT / arm / f"seed-{seed}"
            assert (folder / "status").read_text().startswith("completed")
            attempt = (folder / "completed-attempt").read_text().strip()
            print(json.dumps(audit(folder / f"attempt-{attempt}")), flush=True)
