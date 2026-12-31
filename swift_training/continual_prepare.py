"""Build the pinned GPT-2 stream, or verify an existing snapshot, without training."""

import argparse
from importlib.metadata import version
from itertools import islice
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from urllib.parse import quote

from .continual_data import _expected_counts, audit_snapshot, make_windows, validate_held_out


def _documents(source, tokenizer, skip_rows=0):
    from datasets import load_dataset

    repo, revision = source["repo"], source["revision"]
    path = quote(source["file"])
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"
    dataset = load_dataset(source["format"], data_files=[url], split="train", streaming=True)
    lines = enumerate(dataset)
    if group := source.get("join_lines"):
        for start, row in lines:
            texts = [row[source["field"]]]
            texts.extend(row[source["field"]] for _, row in islice(lines, group - 1))
            yield start, tokenizer.encode("".join(texts), add_special_tokens=False, verbose=False)
    else:
        for index, row in islice(lines, skip_rows, None):
            yield index, tokenizer.encode(row[source["field"]], add_special_tokens=False, verbose=False)


def _source_windows(source, tokenizer, protocol, skip_rows=0):
    eos = None if source.get("join_lines") else protocol["eos_token_id"]
    return make_windows(_documents(source, tokenizer, skip_rows), protocol["window_tokens"], eos)


def _write_rows(directory, key, rows):
    with (directory / f"{key}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def _first_rows(source, tokenizer, protocol, count, key):
    windows = _source_windows(source, tokenizer, protocol)
    try:
        rows = list(islice(windows, count))
    finally:
        windows.close()
    if len(rows) != count:
        raise ValueError(f"{key}: expected {count} windows from the pinned source, got {len(rows)}")
    return rows


def _training_rows(source, tokenizer, protocol, needed, skip_rows, overlaps, seen, key):
    rows, rejected = [], 0
    candidates = needed + needed // 4 + 256
    windows = _source_windows(source, tokenizer, protocol, skip_rows)
    try:
        for row in windows:
            tokens = tuple(row["input_ids"])
            if tokens in seen or overlaps(tokens):
                rejected += 1
                continue
            seen.add(tokens)
            rows.append(row)
            if len(rows) == candidates:
                break
    finally:
        windows.close()
    if len(rows) < needed:
        raise ValueError(f"{key}: {len(rows)} clean windows available, {needed} required")
    print(f"{key}: {needed} selected from {len(rows)} clean windows, {rejected} filtered", flush=True)
    return random.Random(protocol["data_selection_seed"]).sample(rows, needed)


def _tokenizer(path, protocol):
    from transformers import AutoTokenizer

    for filename, expected in protocol["tokenizer"]["files"].items():
        with (path / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"tokenizer SHA-256 mismatch: {filename}")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if len(tokenizer) != protocol["vocab_size"] or tokenizer.eos_token_id != protocol["eos_token_id"]:
        raise ValueError("tokenizer vocabulary or EOS does not match the protocol")
    return tokenizer


def prepare_snapshot(protocol, tokenizer_path, output):
    """Write audited token windows and promote the output only after validation."""
    if output.exists():
        raise FileExistsError(output)
    tokenizer = _tokenizer(tokenizer_path, protocol)
    train, held, classifier = _expected_counts(protocol)
    sources = protocol["sources"]
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as scratch:
        staged = Path(scratch) / "snapshot"
        staged.mkdir()
        validation = []
        held_end = {}
        for key, count in {**held, **classifier}.items():
            domain = key.removesuffix("_val")
            rows = _first_rows(sources[domain], tokenizer, protocol, count, key)
            if key in held:
                validation.extend(row["input_ids"] for row in rows)
            if domain in train:
                held_end[domain] = rows[-1]["documents"][-1] + 1
            _write_rows(staged, key, rows)
            print(f"{key}: {count} reference windows", flush=True)

        overlaps = validate_held_out(validation, protocol["held_out_span"])
        seen = set()
        for key, count in train.items():
            rows = _training_rows(sources[key], tokenizer, protocol, count, held_end[key],
                                  overlaps, seen, key)
            _write_rows(staged, key, rows)
        manifest = audit_snapshot(staged, protocol)
        manifest["packages"] = {name: version(name) for name in ("datasets", "transformers", "tokenizers")}
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                              encoding="utf-8")
        staged.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if args.verify:
        manifest = audit_snapshot(args.output, protocol)
        saved = json.loads((args.output / "manifest.json").read_text(encoding="utf-8"))
        if manifest != {key: saved[key] for key in manifest}:
            raise ValueError("snapshot differs from its manifest")
    else:
        if args.tokenizer is None:
            parser.error("--tokenizer is required to prepare a snapshot")
        manifest = prepare_snapshot(protocol, args.tokenizer, args.output)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
