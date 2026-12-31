#!/usr/bin/env bash
# Run from the checkout as: bash tests/continual_resume.sh [cpu|GPU] [arm] [days] [pause_day]
set -euo pipefail

device="${1:-cpu}"
arm="${2:-day_whole_morning_evening_once}"
days="${3:-2}"
pause="${4:-1}"
printf -v pause_checkpoint 'day-%04d' "$pause"
printf -v final_checkpoint 'day-%04d' "$days"
if [[ "$device" == cpu ]]; then
  hardware=(--cpu)
else
  hardware=(--gpus "$device")
fi
mkdir -p .cache/continual
work="$(mktemp -d "$PWD/.cache/continual/resume-check.XXXXXX")"
image="${CL_IMAGE:-continual-learning:cu126}"
fixture_mounts=(--mount "type=bind,src=$PWD,dst=/project,readonly"
                --mount "type=bind,src=$work,dst=/results")
docker run --rm --network none --user "$(id -u):$(id -g)" --env PYTHONPATH=/project \
  "${fixture_mounts[@]}" --workdir /project --entrypoint python "$image" \
  -B tests/continual_tiny_fixture.py /results/fixture "$days"

launch=(python3 -B -m swift_training run gpt2-continual "${hardware[@]}"
        --model "$work/fixture/model" --train "$work/fixture/data"
        --protocol "$work/fixture/protocol.json" --arm "$arm" --days "$days" --micro-batch 1)
"${launch[@]}" --seed 19 --out "$work/full" > "$work/full.log" 2>&1 || {
  tail -n 30 "$work/full.log"
  exit 1
}
status=0
"${launch[@]}" --seed 19 --out "$work/paused" --stop-after-day "$pause" \
  > "$work/paused.log" 2>&1 || status=$?
if [[ "$status" != 130 ]]; then
  tail -n 30 "$work/paused.log"
  exit 1
fi
state="$work/paused/output/checkpoints/$pause_checkpoint"
"${launch[@]}" --seed 19 --out "$work/resumed" --resume "$state" > "$work/resumed.log" 2>&1 || {
  tail -n 30 "$work/resumed.log"
  exit 1
}
if "${launch[@]}" --seed 20 --out "$work/mismatch" --resume "$state" > "$work/mismatch.log" 2>&1; then
  echo "Incompatible checkpoint unexpectedly ran"
  exit 1
fi
grep -F 'incompatible continual checkpoint: seed' "$work/mismatch.log"
if (( pause >= 3 )); then
  printf -v previous 'day-%04d' "$((pause - 1))"
  "${launch[@]}" --seed 19 --out "$work/fallback" --resume "$work/paused/output/checkpoints/$previous"     > "$work/fallback.log" 2>&1 || {
    tail -n 30 "$work/fallback.log"
    exit 1
  }
fi
"${launch[@]}" --seed 19 --out "$work/reexport" --resume "$work/full/output/checkpoints/$final_checkpoint"   > "$work/reexport.log" 2>&1 || {
  tail -n 30 "$work/reexport.log"
  exit 1
}
docker run --rm --network none --user "$(id -u):$(id -g)" \
  "${fixture_mounts[@]}" --workdir /project --entrypoint python "$image" \
  -B tests/continual_resume_checks.py /results "$days" "$pause"
printf 'Resume evidence: %s\n' "$work"
