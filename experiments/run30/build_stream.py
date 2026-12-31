"""Rebuild GPT-2 windows from immutable source shards in the offline container."""
from collections import Counter
import gzip
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
from shutil import copyfile

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from replay_runtime import Expert, night_windows, spec_dict, write_dreams

ROOT = Path(__file__).parent
OUT = Path("/output/run30_gpt2medium")


def documents(name):
    if name in ("code", "c4"):
        field = "content" if name == "code" else "text"
        with gzip.open(f"/streams/{name}.gz", "rt", encoding="utf-8") as source:
            for line in source:
                yield json.loads(line)[field]
        return
    folder = "/external" if name in ("web", "pile") else "/streams"
    table = pq.ParquetFile(f"{folder}/{name}.parquet")
    lines = (text for batch in table.iter_batches(128, columns=["text"])
             for text in batch.column(0).to_pylist())
    if name in ("web", "general"):
        while group := list(islice(lines, 500)):
            yield "".join(group)
    else:
        yield from lines


def pack(docs, tokenize, count, eos=True):
    # Discard the remainder of the last document at the validation boundary.
    ids = []
    for doc in docs:
        ids.extend(tokenize(doc)["input_ids"])
        if eos:
            ids.append(50256)
        if len(ids) >= count * 257:
            return torch.tensor(ids[:count * 257], dtype=torch.long).view(count, 257)
    raise ValueError(f"Source exhausted before {count} windows")


def select(docs, tokenize, held, count):
    # Compare exact 32-token spans at every validation position and every eighth training position.
    width = 32 * held.element_size()
    step = held.element_size()
    end = (held.shape[1] - 32 + 1) * step
    spans = set()
    for r in held.numpy():
        row = r.tobytes()
        spans.update(row[i:i + width] for i in range(0, end, step))
    pool = count + count // 4 + 256
    for _ in range(6):
        candidates = pack(docs(), tokenize, pool)
        keep = []
        for j, r in enumerate(candidates.numpy()):
            row = r.tobytes()
            if all(row[i:i + width] not in spans for i in range(0, end, 8 * step)):
                keep.append(j)
        if len(keep) >= count:
            order = torch.randperm(len(keep), generator=torch.Generator().manual_seed(23))
            return candidates[torch.tensor(keep)[order[:count]]]
        pool = int(pool * 1.5)
    raise ValueError("Insufficient distinct training windows")


def rebuild(settings):
    tok = AutoTokenizer.from_pretrained("/model", local_files_only=True)
    tok.model_max_length = 10**9
    cfg = settings["A"]
    counts = Counter()
    for entry in cfg["schedule_of"][1:]:
        for name, fraction in spec_dict(entry).items():
            counts[name] += round(cfg["day"] * fraction)
    n = settings["N_VAL"]
    data = dict(train={}, val={"web": pack(documents("web"), tok, n, False)})
    for name, count in counts.items():
        print(name, count, flush=True)
        docs = enumerate(documents(name))
        held = pack((text for _, text in docs), tok, n)
        start = next(docs)[0]
        data["val"][name] = held
        data["train"][name] = select(lambda: islice(documents(name), start, None), tok, held, count)
    for name in ("c4", "pile"):
        data["val"][name] = pack(documents(name), tok, n)
    data["general"] = pack(documents("general"), tok, settings["N_GENERAL"], False)
    data["samples_of"] = "gpt2-medium"
    expected = json.loads((ROOT / "medium/clean/clean-input-hashes.json").read_bytes())
    for day in range(1, 39):
        digest = sha256(night_windows(data, cfg, day).numpy().tobytes()).hexdigest()
        if digest != expected[str(day + 38)]:
            raise ValueError(f"Day {day} stream differs: {digest}")
    print("Verified 38 ordered training days")
    return data


def main():
    settings = ROOT / "settings.json"
    data = rebuild(json.loads(settings.read_bytes()))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "data30_gpt2-medium_T256.pt"
    torch.save(data, path)
    print("Stream", sha256(path.read_bytes()).hexdigest(), flush=True)
    copyfile(settings, OUT / "settings30.json")
    model = AutoModelForCausalLM.from_pretrained(
        "/model", local_files_only=True, dtype=torch.float32, attn_implementation="sdpa"
    ).cuda().eval()
    samples = write_dreams(Expert(model.transformer, frozen=True), 512, 257, 16, 50257,
                           torch.Generator(device="cuda:0").manual_seed(23), 64)
    torch.save(samples, OUT / "samples.pt")


if __name__ == "__main__":
    main()
