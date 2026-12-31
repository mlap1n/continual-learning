"""Build the Granite inputs from Wikipedia revisions and pinned English sources.

Each manifest entry is [document, window_index]. For Wikipedia the document is
a revision ID. WikiText uses the zero-based article index and C4 the zero-based
line number within the specified validation shard. Each window is 257 tokens.
"""
import gzip
import hashlib
import json
import re
from pathlib import Path

MANIFEST = json.loads(Path(__file__).with_name("windows.json").read_text(encoding="utf-8"))
ROOT = Path("/data/granite-kl-v2")
WEIGHTS = Path("/data/models") / MANIFEST["model"].split("/")[-1]
WIDTH = 257


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected file contents in {path}")


def check_model():
    """Verify the pinned Granite revision entirely offline."""
    for name, expected in MANIFEST["files"].items():
        verify(WEIGHTS / name, expected)


def ensure_model():
    missing = [name for name in MANIFEST["files"] if not (WEIGHTS / name).is_file()]
    if missing:
        from huggingface_hub import snapshot_download

        snapshot_download(MANIFEST["model"], revision=MANIFEST["revision"],
                          local_dir=WEIGHTS, allow_patterns=missing)
    check_model()


def validate(windows):
    import torch

    if set(windows) != set(MANIFEST["windows"]):
        raise ValueError("Unexpected Granite splits")
    digest = hashlib.sha256()
    for name, refs in MANIFEST["windows"].items():
        x = windows[name]
        if x.dtype != torch.long or x.shape != (len(refs), WIDTH):
            raise ValueError(f"Wrong window layout in {name}")
        digest.update(x.numpy().astype("<i8", copy=False).tobytes())
    if digest.hexdigest() != MANIFEST["sha256"]:
        raise ValueError("Granite token IDs or their order differ from the study")


def load_windows():
    """Validate token contents independently of PyTorch serialization details."""
    import torch

    windows = torch.load(ROOT / "windows.pt", map_location="cpu", weights_only=True)
    validate(windows)
    return windows


def external(name):
    spec = MANIFEST["external"][name]
    path = Path("/data") / "external" / spec["file"]
    if not path.exists():
        import requests

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        with requests.get(spec["url"], timeout=120, stream=True) as response:
            response.raise_for_status()
            with tmp.open("wb") as stream:
                for block in response.iter_content(1024 * 1024):
                    stream.write(block)
        verify(tmp, spec["sha256"])
        tmp.replace(path)
    verify(path, spec["sha256"])
    return path


def english(name, ids):
    if name == "c4":
        docs = {}
        with gzip.open(external("c4"), "rt", encoding="utf-8") as stream:
            for i, line in enumerate(stream):
                if i in ids:
                    docs[i] = json.loads(line)["text"]
                    if len(docs) == len(ids):
                        break
        return docs
    import pyarrow.parquet as pq

    parts = []
    for line in pq.read_table(external("web"), columns=["text"])["text"].to_pylist():
        if re.fullmatch(r"= [^=]+ =", line.strip()):
            parts.append([])
        if parts:
            parts[-1].append(line)
    return {i: "\n".join(parts[i]) for i in ids}


def prepare():
    from wikipedia import build
    import torch
    from transformers import AutoTokenizer

    ensure_model()
    if (ROOT / "windows.pt").is_file():
        load_windows()
        print("Verified existing Granite windows")
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(WEIGHTS, local_files_only=True)
    windows = build(MANIFEST["windows"], tokenizer)
    for name in ("wiki", "c4"):
        pairs = MANIFEST["windows"][name]
        docs = english(name, {i for i, _ in pairs})
        tokens = {i: tokenizer.encode(text, add_special_tokens=False, verbose=False)
                  for i, text in docs.items()}
        windows[name] = torch.tensor([tokens[i][j * WIDTH:(j + 1) * WIDTH] for i, j in pairs])
    validate(windows)
    tmp = ROOT / "windows.tmp"
    torch.save(windows, tmp)
    tmp.replace(ROOT / "windows.pt")
    print("Verified all Granite inputs")


if __name__ == "__main__":
    prepare()
