"""Pin the paired Run 30 streams and an identical leak-filtered holdout for every arm."""
import hashlib
import json
import random
from pathlib import Path

import torch

from model_profiles import PROFILE

ROOT = Path("/reference")
CACHE = ROOT / "run30_gpt2medium/data30_gpt2-medium_T256.pt"
SOURCE = ROOT / "local-cpu/moe-stream-pilot/routing-schedule-results.json"
MODEL = Path("/model")
OUT = Path("/out")
WEIGHTS = PROFILE.weights_sha256
CACHE_SHA = "20e903bceabe9c281cb155253b91712bda9495c9cb872b78fd1f41998b59a4c2"
SOURCE_SHA = "59d25fd592130781b65581458e1a1379b6a2c9e53c3a2aabf5857f1e7db5e031"
DOMAINS = ("code", "german", "pubmed", "dutch", "french", "web", "c4", "pile")
PHASES = ("code", "german", "code", "pubmed", "german")
ORDERS = {"original": [0,1,2,3,4], "reordered": [0,3,1,2,4]}

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else legacy_digest(f)

def legacy_digest(f):
    h = hashlib.sha256()
    for block in iter(lambda: f.read(1024*1024), b""):
        h.update(block)
    return h.hexdigest()

def save(path, value):
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    stage.replace(path)

def grams(row):
    raw = row.contiguous().numpy().astype("<i4", copy=False).tobytes()
    return (raw[i:i+128] for i in range(0, len(raw)-127, 4))

def inventory():
    for path, expected in [(CACHE, CACHE_SHA), (SOURCE, SOURCE_SHA), (MODEL/"model.safetensors", WEIGHTS)]:
        if digest(path) != expected:
            raise ValueError(f"Incorrect pinned input: {path}")
    cache = torch.load(CACHE, weights_only=True, map_location="cpu", mmap=True)
    ref = json.loads(SOURCE.read_bytes())
    assert ref["block_indices_zero_based"] == ORDERS and set(cache["val"]) == set(DOMAINS)
    train_indices = {s: ref["source"][s]["training"] for s in ("0","1")}
    assert all(len(blocks)==5 and all(len(x)==64 for x in blocks) for blocks in train_indices.values())
    owners = {}
    for domain in DOMAINS:
        assert tuple(cache["val"][domain].shape) == (128,257)
        for i,row in enumerate(cache["val"][domain]):
            for gram in set(grams(row)):
                owners.setdefault(gram, []).append((domain,i))
    bad = set()
    for rows in cache["train"].values():
        for row in rows:
            for gram in grams(row):
                if gram in owners:
                    bad.update(owners[gram])
    selected, rejected = {}, {}
    seen = set()
    for n,domain in enumerate(DOMAINS):
        ids = list(range(128))
        random.Random(20261130+n).shuffle(ids)
        rejected[domain] = sorted(i for d,i in bad if d == domain)
        chosen = []
        for i in ids:
            shingles = set(grams(cache["val"][domain][i]))
            if (domain,i) in bad or not seen.isdisjoint(shingles):
                continue
            seen.update(shingles)
            chosen.append(i)
            if len(chosen) == 24:
                break
        assert len(chosen) == 24
        selected[domain] = chosen
    result = dict(cache_sha256=CACHE_SHA, model_sha256=WEIGHTS, source_sha256=SOURCE_SHA,
                  validation=selected, train=train_indices, excluded_train_overlap=rejected,
                  train_cache_windows=sum(map(len,cache["train"].values())), tokens_per_eval_window=256)
    save(OUT/"selection.json", result)
    print(json.dumps({k:len(v) for k,v in rejected.items()}), flush=True)

if __name__=="__main__":
    inventory()
