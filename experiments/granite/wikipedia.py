"""Sample disjoint article windows from the November 2023 Wikimedia dump."""
import hashlib
from pathlib import Path
from struct import pack

from download import verify

COUNTS = {
    "nl_cal": 64, "de_cal": 64, "nl_train": 608, "de_train": 608, "de_next": 608,
    "de_reverse_train": 608, "nl_reverse_train": 608, "nl_reverse_next": 608,
    "nl": 512, "de": 512,
}
WIDTH = 257


def articles(spec):
    import pyarrow.parquet as pq

    path = Path("/data/external") / spec["file"]
    verify(path, spec["sha256"])
    # Bound memory and work independently of the size of the full dump.
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["id", "text"]):
        for row in batch.to_pylist():
            yield int(row["id"]), row["text"]


def sample(manifest, tokenizer, english):
    """Select the pinned article IDs and offsets. Used only when creating a new release."""
    from itertools import islice

    # Store exact spans, independent of Python's randomized hash and machine word size.
    def keys(row):
        raw = pack("<257I", *row)
        return {raw[i:i + 128] for i in range(0, len(raw) - 127, 4)}

    seen = set()
    for rows in english.values():
        for row in rows.tolist():
            seen.update(keys(row))
    selected = {}
    specials = set(manifest["special"])
    for lang in ("nl", "de"):
        slots = iter(name for name, count in COUNTS.items() if name.split("_")[0] == lang
                     for _ in range(count))
        name = next(slots)
        candidates = [(hashlib.sha256(f"{lang}:{doc}".encode()).digest(), doc, text[:8192])
                      for doc, text in islice(articles(manifest["dump"][lang]), 32768)
                      if len(text) >= 500]
        for key, doc, text in sorted(candidates):
            tokens = tokenizer.encode(text, add_special_tokens=False, verbose=False)
            count = min(4, (len(tokens) - 1) // WIDTH)
            if count <= 0:
                continue
            offset = int.from_bytes(key[:4], "big") % count
            row = tokens[offset * WIDTH:(offset + 1) * WIDTH]
            if len(set(row)) < 64 or specials.intersection(row):
                continue
            parts = keys(row)
            if not seen.isdisjoint(parts):
                continue
            seen.update(parts)
            selected.setdefault(name, []).append([doc, offset])
            name = next(slots, None)
            if name is None:
                break
        if name is not None:
            raise ValueError(f"Too few eligible articles for {lang}")
    return {key: selected[key] for key in COUNTS}


def build(manifest, tokenizer):
    import torch

    windows = {}
    for lang in ("nl", "de"):
        splits = {key: manifest["windows"][key] for key in COUNTS if key.split("_")[0] == lang}
        ids = {i for pairs in splits.values() for i, _ in pairs}
        if len(ids) != sum(COUNTS[key] for key in splits):
            raise ValueError(f"Expected distinct articles for {lang}")
        tokens = {}
        for doc, text in articles(manifest["dump"][lang]):
            if doc in ids:
                tokens[doc] = tokenizer.encode(text[:8192], add_special_tokens=False, verbose=False)
                if len(tokens) == len(ids):
                    break
        if len(tokens) != len(ids):
            raise ValueError(f"Missing articles in {lang} dump")
        for key, pairs in splits.items():
            windows[key] = torch.tensor([tokens[i][WIDTH*j:WIDTH*(j+1)] for i, j in pairs])
    return windows
