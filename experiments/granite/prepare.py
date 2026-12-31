"""Build the Granite inputs from pinned Wikipedia dumps and pinned English sources.

Each manifest entry is [document, window_index]. For Wikipedia the document is
an article ID. WikiText uses the zero-based article index and C4 the zero-based
line number within the specified validation shard. Each window is 257 tokens.
"""
import gzip
import hashlib
import json
import re
from pathlib import Path

from download import fetch, verify

MANIFEST = json.loads(Path(__file__).with_name("windows.json").read_text(encoding="utf-8"))
ROOT = Path("/data/granite-kl-v3")
WEIGHTS = Path("/data/models") / MANIFEST["model"].split("/")[-1]
WIDTH = 257


def check_model():
    """Verify the pinned Granite revision entirely offline."""
    for name, expected in MANIFEST["files"].items():
        verify(WEIGHTS / name, expected)


def window_digest(windows, splits):
    import torch

    if set(windows) != set(splits):
        raise ValueError("Unexpected Granite splits")
    digest = hashlib.sha256()
    for name, refs in splits.items():
        x = windows[name]
        if x.dtype != torch.long or x.shape != (len(refs), WIDTH):
            raise ValueError(f"Wrong window layout in {name}")
        digest.update(x.numpy().astype("<i8", copy=False).tobytes())
    return digest.hexdigest()


def validate(windows):
    if window_digest(windows, MANIFEST["windows"]) != MANIFEST["sha256"]:
        raise ValueError("Granite token IDs or their order differ from the pinned dump manifest")


def load_windows():
    """Validate token contents independently of PyTorch serialization details."""
    import torch

    windows = torch.load(ROOT / "windows.pt", map_location="cpu", weights_only=True)
    validate(windows)
    return windows


def external(name):
    spec = MANIFEST["external"][name]
    path = Path("/data") / "external" / spec["file"]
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

    fetch(MANIFEST, WEIGHTS)
    if (ROOT / "windows.pt").is_file():
        load_windows()
        print("Verified existing Granite windows")
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(WEIGHTS, local_files_only=True)
    windows = build(MANIFEST, tokenizer)
    windows.update(english_windows(tokenizer))
    validate(windows)
    tmp = ROOT / "windows.tmp"
    torch.save(windows, tmp)
    tmp.replace(ROOT / "windows.pt")
    print("Verified 5,824 Granite windows", MANIFEST["sha256"])


def english_windows(tokenizer):
    import torch
    windows = {}
    for name in ("wiki", "c4"):
        pairs = MANIFEST["windows"][name]
        docs = english(name, {i for i, _ in pairs})
        tokens = {i: tokenizer.encode(text, add_special_tokens=False, verbose=False)
                  for i, text in docs.items()}
        windows[name] = torch.tensor([tokens[i][j * WIDTH:(j + 1) * WIDTH] for i, j in pairs])
    return windows


if __name__ == "__main__":
    prepare()
