"""Rebuild the independent benchmark from the pinned source snapshots."""

from hashlib import file_digest, sha256
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from selection import EXTERNAL, INPUT, build

OUT = Path("/output")
REF = Path("/reference/run30_gpt2medium")


def checked(path, expected):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected digest for {path}")
    return path


def main():
    spec = json.loads(Path(__file__).with_name("manifest.json").read_bytes())
    for name, metadata in spec["input_sources"].items():
        checked(INPUT / metadata.get("file", f"{name}.jsonl"), metadata["sha256"])
    for metadata in spec["external_sources"].values():
        checked(EXTERNAL / metadata["file"], metadata["sha256"])
    settings = checked(REF / "settings30.json",
                       "0a725e7d9c7782ee59ceba4daa1f88ac079195912f88518b1cc3203e77fc9bec")
    cache = checked(REF / "data30_gpt2-medium_T256.pt",
                    "20e903bceabe9c281cb155253b91712bda9495c9cb872b78fd1f41998b59a4c2")
    model = Path("/model")
    checked(model / "tokenizer.json", "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6")
    data = torch.load(cache, weights_only=True, mmap=True, map_location="cpu")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    stream = build(data, json.loads(settings.read_bytes())["A"], tokenizer)
    archive = {}
    for _ in spec["fresh"]:
        name, rows, _, _ = next(stream)
        archive[name] = dict(rows=rows, groups=list(range(len(rows))), ids=list(range(len(rows))))
    fresh, details = next(stream)
    for name, metadata in spec["fresh"].items():
        actual = details[name]
        if (actual["windows"], actual["clusters"], actual["sha256"]) != (
            metadata["windows"], metadata["clusters"], metadata["sha256"]
        ):
            raise ValueError(f"{name}: rebuilt windows differ from the pinned selection")
    path = OUT / "windows.pending"
    if (OUT / "windows.pt").exists():
        raise FileExistsError("Use a new benchmark output directory")
    torch.save(dict(archive=archive, fresh=fresh), path)
    if sha256(path.read_bytes()).hexdigest() != spec["windows_file_sha256"]:
        raise ValueError("Rebuilt file bytes differ; use the pinned project runtime and snapshot")
    path.rename(OUT / "windows.pt")


if __name__ == "__main__":
    main()
