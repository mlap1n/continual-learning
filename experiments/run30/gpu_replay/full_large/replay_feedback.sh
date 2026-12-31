#!/usr/bin/env bash
# Run from the repository root.
set -euo pipefail

root=$(pwd -P)
export CL_PROJECT="$root"
mkdir -p "$root/runs"
src=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp -d "$root/runs/cl08-feedback-large-XXXXXXXX")
start=$(date +%s)
deadline=$((start + 43200))
prior="${CL_LARGE_MATRIX:-$root/runs/cl08-large-matrix}"

printf 'Output directory: %s\n' "$out"
cp "$src"/*.py "$src/optimizer-layout.json" "$out/"
python3 -B - "$src/feedback-protocol.json" "$out" "$start" "$deadline" "$root" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

template, directory, start, deadline, checkout = sys.argv[1:]
out = Path(directory)
protocol = json.loads(Path(template).read_bytes())
for directory, key in [(out, "code_sha256"), (Path(checkout), "checkout_sha256")]:
    for name, expected in protocol[key].items():
        path = directory / name
        archived = {
            "runs/cl08-medium-replay/": "CL_MEDIUM_REPLAY",
            "runs/cl08-large-matrix/": "CL_LARGE_MATRIX",
        }
        for prefix, variable in archived.items():
            if name.startswith(prefix) and variable in os.environ:
                path = Path(os.environ[variable]) / name.removeprefix(prefix)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"File differs from the recorded protocol: {name}")
protocol.update(start_epoch=int(start), deadline_epoch=int(deadline))
(out / "protocol.json").write_text(json.dumps(protocol, indent=2))
PY
python3 -B "$out/guard_large.py" preflight "$deadline" --feedback
python3 -B "$out/guard_large.py" matrix "$deadline" --feedback
python3 -B "$out/feedback_report.py" "$out" "$prior"
