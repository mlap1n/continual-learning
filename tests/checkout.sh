#!/usr/bin/env bash
# No downloads, Docker daemon or GPU required.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
python3 -m unittest discover -s tests -v
python3 -m swift_training list
for script in tests/*.sh experiments/granite/run.sh; do
    bash -n "$script"
done
for profile in medium-free medium-nodream xl-nodream xl-six; do
    python3 -m swift_training.run30 train "$profile" --out "/tmp/plan-$profile" --plan >/dev/null
done
python3 -m swift_training.run30 prepare-stream --out /tmp/plan-reference --plan >/dev/null
python3 -m swift_training.run30 prepare-benchmark --sources data/benchmark-input \
    --external data/external --out /tmp/plan-benchmark --plan >/dev/null
python3 -m swift_training.run30 score --checkpoint data/models/gpt2-medium \
    --out /tmp/plan-score --plan >/dev/null
