"""Read the pinned independent evaluation windows."""

from hashlib import file_digest, sha256
import json
from pathlib import Path

import torch

AUDIT = Path("/audit")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def benchmark():
    spec = json.loads((AUDIT / "manifest.json").read_bytes())
    path = AUDIT / "windows.pt"
    if digest(path) != spec["windows_file_sha256"]:
        raise ValueError("Unexpected benchmark file")
    samples = torch.load(path, weights_only=True, mmap=True, map_location="cpu")["fresh"]
    if set(samples) != set(spec["fresh"]):
        raise ValueError("Unexpected benchmark domains")
    for name, details in spec["fresh"].items():
        rows = samples[name]["rows"]
        if rows.shape != (details["windows"], spec["width"]):
            raise ValueError(f"{name}: unexpected benchmark shape")
        if sha256(rows.contiguous().numpy().tobytes()).hexdigest() != details["sha256"]:
            raise ValueError(f"{name}: unexpected benchmark windows")
        yield name, rows
