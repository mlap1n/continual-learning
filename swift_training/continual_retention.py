"""Retain the last two checkpoints published by the current continual run."""

import json
import re
from shutil import rmtree


def prune_published_checkpoints(parent, identity):
    completed = []
    for folder in parent.iterdir():
        match = re.fullmatch(r"day-([0-9]{4,})", folder.name)
        if match is None or folder.is_symlink() or not folder.is_dir():
            continue
        day = int(match[1])
        if day < 1 or folder.name != f"day-{day:04d}":
            continue

        files = {path.name: path for path in folder.iterdir()}
        if files.keys() != {"checkpoint.json", "training_state.pt"}:
            continue
        if any(path.is_symlink() or not path.is_file() for path in files.values()):
            continue
        try:
            metadata = json.loads(files["checkpoint.json"].read_text(encoding="utf-8"))
            state_bytes = files["training_state.pt"].stat().st_size
        except (OSError, ValueError):
            continue
        if (state_bytes and isinstance(metadata, dict) and metadata.get("version") == 1
                and metadata.get("completed_day") == day and metadata.get("identity") == identity):
            completed.append((day, folder))

    for _, folder in sorted(completed)[:-2]:
        rmtree(folder)
