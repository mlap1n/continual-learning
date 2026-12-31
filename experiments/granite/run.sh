#!/usr/bin/env bash
# Run from any directory. Only the preparation step uses the network.
set -euo pipefail
cd "$(dirname "$0")/../.."
image=${CL_IMAGE:-continual-learning:cu126}
root=$PWD
command=${1:-}
shift || true
opts=(--rm --user "$(id -u):$(id -g)" --shm-size=512m
      -e HOME=/tmp -e HF_HOME=/tmp/hf -e HF_HUB_DISABLE_XET=1
      -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 -e TOKENIZERS_PARALLELISM=false
      -e PYTHONDONTWRITEBYTECODE=1 -e TORCH_DISABLE_NATIVE_JIT=1 -e CUBLAS_WORKSPACE_CONFIG=:4096:8
      -v "$root/experiments/granite:/experiment:ro" -w /experiment --entrypoint python)
if [[ "$command" == prepare ]]; then
    mkdir -p data/models data/external data/granite-kl-v3
    exec docker run "${opts[@]}" -v "$root/data/models:/data/models" \
        -v "$root/data/external:/data/external" -v "$root/data/granite-kl-v3:/data/granite-kl-v3" \
        "$image" -u prepare.py
fi

opts+=(--network none -e HF_HUB_OFFLINE=1)
case "$command" in
    check)
        exec docker run "${opts[@]}" "$image" -m unittest -v test_granite ;;
    train|smoke|calibrate)
        [[ -f data/granite-kl-v3/windows.pt ]] || { echo "Run prepare first." >&2; exit 1; }
        opts+=(--gpus "device=${GPU:-0}" -v "$root/data/models:/data/models:ro"
               -v "$root/data/granite-kl-v3:/data/granite-kl-v3:ro")
        if [[ "$command" == calibrate ]]; then
            exec docker run "${opts[@]}" "$image" -u train.py --calibrate-only
        fi
        if [[ "$command" == smoke ]]; then
            exec docker run "${opts[@]}" "$image" -u train.py --smoke --seed 0 "$@"
        fi
        mkdir -p runs/granite-kl-v3
        exec docker run "${opts[@]}" -v "$root/runs/granite-kl-v3:/out" "$image" -u train.py "$@" ;;
    summary)
        [[ -d runs/granite-kl-v3 ]] || { echo "No Granite results yet." >&2; exit 1; }
        exec docker run "${opts[@]}" -v "$root/runs/granite-kl-v3:/out:ro" "$image" evaluate.py ;;
    *)
        echo "Usage: bash experiments/granite/run.sh {prepare|check|calibrate|smoke|train|summary}" >&2
        exit 2 ;;
esac
