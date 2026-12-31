"""Audit CL-04 outputs from the pilot checkpoint without running a model."""

import json
from pathlib import Path
import sys

from safetensors import safe_open
import torch


def check(path):
    cp = path / "output/checkpoints/day-0001"
    meta = json.loads((cp / "checkpoint.json").read_text())
    info = json.loads((path / "output/report.json").read_text())
    assert meta["completed_day"] == 1 and meta["history"] == info["days"]
    trainer = torch.load(cp / "training_state.pt", map_location="cpu", weights_only=True, mmap=True)
    previous = trainer["optimizer"]["state"]
    assert previous and all(s["step"].item() == meta["step"] for s in previous.values())
    assert all(s["exp_avg"].shape == s["exp_avg_sq"].shape for s in previous.values())
    assert trainer["cuda_rng"].numel() and trainer["torch_rng"].numel() and trainer["python_rng"]
    assert trainer["ema"] is None
    model = trainer["model"]
    export = path / "output/export"
    assert (export / "tokenizer.json").is_file() and (export / "config.json").is_file()
    with safe_open(export / "model.safetensors", framework="pt", device="cpu") as weights:
        names = set(weights.keys())
        assert set(model) == names | {"lm_head.weight"}
        assert torch.equal(model["lm_head.weight"], model["transformer.wte.weight"])
        for name in names:
            assert model[name].dtype == torch.float32, name
            assert torch.equal(model[name], weights.get_tensor(name)), name
    print(json.dumps({
        "case": path.name, "optimizer_steps": meta["step"], "tensor_count": len(names),
        "parameters": sum(model[key].numel() for key in names),
        "training_bytes": (cp / "training_state.pt").stat().st_size,
        "export_weights_bytes": (export / "model.safetensors").stat().st_size,
    }), flush=True)


torch.set_num_threads(1)
for argument in sys.argv[1:]:
    check(Path(argument))
