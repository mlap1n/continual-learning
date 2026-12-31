"""Read and audit a versioned token stream for GPT-2 continual learning."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path


def domain_slices(phases, day_windows):
    """Allocate each day's source records in order, with no slice reuse."""
    offsets = defaultdict(int)
    for days, counts in phases:
        if days < 1 or sum(counts.values()) != day_windows or min(counts.values()) < 1:
            raise ValueError("every stream phase must fill whole days with positive domain counts")
        for _ in range(days):
            parts = {}
            for domain, count in counts.items():
                start = offsets[domain]
                parts[domain] = (start, start + count)
                offsets[domain] += count
            yield parts


def make_windows(documents, width, eos_token_id):
    """Pack consecutive tokens while retaining the source row IDs of each window."""
    if width < 2:
        raise ValueError("a text window needs at least two tokens")
    tokens, rows = [], []
    for row, ids in documents:
        suffix = [] if eos_token_id is None else [eos_token_id]
        offset = 0
        for token in [*ids, *suffix]:
            tokens.append(token)
            if offset == 0 or not rows:
                rows.append(row)
            offset += 1
            if len(tokens) == width:
                yield {"input_ids": tokens, "documents": rows}
                tokens, rows = [], []


def validate_held_out(held, span):
    if span < 1:
        raise ValueError("held-out span must be positive")
    substrings = {tuple(row[i:i + span]) for row in held for i in range(len(row) - span + 1)}

    def overlaps(tokens):
        return any(tuple(tokens[i:i + span]) in substrings for i in range(len(tokens) - span + 1))

    return overlaps


def _expected_counts(protocol):
    sources = protocol["sources"]
    counts = {}
    for day in domain_slices(protocol["phases"], protocol["day_windows"]):
        for domain, (_, end) in day.items():
            counts[domain] = end
    held = {f"{domain}_val": sources[domain]["validation_windows"] for domain in counts}
    held.update({key: source["windows"] for key, source in sources.items()
                 if source.get("role") == "evaluation"})
    classifier = {key: source["windows"] for key, source in sources.items()
                  if source.get("role") == "classifier"}
    return counts, held, classifier


def _read_windows(path, width, vocab_size):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            tokens, documents = row["input_ids"], row["documents"]
            if len(tokens) != width or any(type(token) is not int or not 0 <= token < vocab_size
                                           for token in tokens):
                raise ValueError(f"{path}:{number}: invalid token window")
            if (not documents or any(type(index) is not int or index < 0 for index in documents)
                    or documents != sorted(set(documents))):
                raise ValueError(f"{path}:{number}: invalid source document IDs")
            yield tuple(tokens), documents


def audit_snapshot(root, protocol):
    """Check shape, document disjointness and exact held-out overlap, then hash files."""
    root = Path(root)
    train, held, classifier = _expected_counts(protocol)
    width, vocab_size = protocol["window_tokens"], protocol["vocab_size"]
    span = protocol["held_out_span"]
    if span > width:
        raise ValueError("held-out span exceeds the window width")
    files = {}
    validation = []
    held_documents = defaultdict(set)
    seen_training = set()
    overlaps = None

    for key, expected in {**held, **classifier, **train}.items():
        path = root / f"{key}.jsonl"
        count = 0
        if key in train and overlaps is None:
            overlaps = validate_held_out(validation, span)
        for tokens, documents in _read_windows(path, width, vocab_size):
            if key in held:
                validation.append(tokens)
                if key.endswith("_val"):
                    held_documents[key[:-4]].update(documents)
            if key in train:
                if held_documents[key].intersection(documents):
                    raise ValueError(f"{key}: document used in train and held-out")
                if overlaps(tokens):
                    raise ValueError(f"{key}: found a shared {span}-token held-out span")
                if tokens in seen_training:
                    raise ValueError(f"{key}: repeated training window")
                seen_training.add(tokens)
            count += 1
        if count != expected:
            raise ValueError(f"{key}: expected {expected} windows, got {count}")
        with path.open("rb") as stream:
            files[key] = {"rows": count, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}

    return {"protocol_id": protocol["id"], "protocol_sha256": protocol_digest(protocol), "windows": files}


def protocol_digest(protocol):
    """Preserve the semantic order of domain slices inside each phase."""
    ordered_phases = [[days, list(counts.items())] for days, counts in protocol["phases"]]
    fingerprinted = {**protocol, "phases": ordered_phases}
    encoded = json.dumps(fingerprinted, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_verified_snapshot(root, protocol, expected_manifest=None):
    """Load the exact already-audited bytes into memory for an offline run."""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if expected_manifest is not None:
        expected = json.loads(expected_manifest.read_text(encoding="utf-8"))
        if manifest != expected:
            raise ValueError("dataset manifest differs from the pinned snapshot")
    if manifest["protocol_id"] != protocol["id"] or manifest["protocol_sha256"] != protocol_digest(protocol):
        raise ValueError("dataset manifest does not match the continual protocol")

    train, held, classifier = _expected_counts(protocol)
    counts = {**train, **held, **classifier}
    files = manifest["windows"]
    if files.keys() != counts.keys():
        raise ValueError("dataset manifest has unexpected or missing token files")
    tokens = {}
    for key, expected_rows in counts.items():
        raw = (root / f"{key}.jsonl").read_bytes()
        if hashlib.sha256(raw).hexdigest() != files[key]["sha256"]:
            raise ValueError(f"{key}: token file digest does not match the manifest")
        rows = [json.loads(line)["input_ids"] for line in raw.splitlines()]
        if len(rows) != expected_rows or files[key]["rows"] != expected_rows:
            raise ValueError(f"{key}: token window count does not match the protocol")
        if any(len(row) != protocol["window_tokens"] for row in rows):
            raise ValueError(f"{key}: token window width does not match the protocol")
        tokens[key] = rows
    return manifest, {key: tokens[key] for key in train}, {key: tokens[key] for key in held}
