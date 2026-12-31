#!/usr/bin/env bash
# Run offline CPU checks with the pinned Run 30 assets.
set -euo pipefail

: "${CL_REFERENCE:?Set CL_REFERENCE using the root README}"
: "${CL_MODELS:?Set CL_MODELS using the root README}"
CL_DIALOGUES="${CL_DIALOGUES:-$PWD/experiments/run30/medium/continuation/dialogues.json}"

docker run --rm --network none --cpus=1 --memory=8g \
  --user "$(id -u):$(id -g)" -v "$PWD:/project:ro" \
  -v "$CL_REFERENCE:/reference:ro" -v "$CL_MODELS/gpt2-medium:/model:ro" \
  -v "$CL_DIALOGUES:/out/dialogues.json:ro" \
  -w /project --entrypoint bash "${CL_IMAGE:-continual-learning:cu126}" -ec '
export PYTHONPATH=/project:/project/experiments/run30 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -B tests/continual_model_checks.py -v
cd experiments/run30
PYTHONPATH="$PWD/local-cpu:$PYTHONPATH" python -B /project/tests/replay_runtime_checks.py -v
python -B -m unittest discover -s fixed_moe -q
python -B -m unittest discover -s local-cpu/moe-stream-pilot -q
python -B -m unittest discover -s gpu_replay/full_large -q
python -B medium/free/test_daily_checkpoint.py
PYTHONPATH="$PWD/medium/continuation:$PYTHONPATH" python -B medium/noisy/test_noise.py
for mode in shared_head shared_all shared_ffn; do
  PYTHONPATH="$PWD/xl_experts/$mode:$PWD/xl_experts/common:$PYTHONPATH" \
    python -B -m unittest discover -s "xl_experts/$mode" -q
done
'
