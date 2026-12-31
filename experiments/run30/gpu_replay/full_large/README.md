# GPT-2 Large Full-Weight CL-08

This directory preserves the runner used for the twelve paired Large experiments. Training, evaluation and frozen-teacher sampling run offline in the same Docker image as the GPT-2-Medium experiments. The Large model and its gradients live on physical GPU 3. Native AdamW keeps its FP32 moment tensors on GPU 0. GPU 1 holds the frozen original Large model during synthetic replay.

Run from the repository root after following the [quick start](../../../../README.md#quick-start). Set `CL_MEDIUM_REPLAY` to the output directory of the [GPT-2-Medium replay experiment](../experiment.py). It must contain the original `selection.json` created by the [dataset preparation script](../dataset.py).

~~~bash
export CL_PROJECT="$PWD"
export CL_MEDIUM_REPLAY=/path/to/medium-replay-run
export CL_LARGE_GPUS=0,3,1
mkdir -p runs
source_dir=experiments/run30/gpu_replay/full_large
run_dir=$(mktemp -d "$PWD/runs/cl08-large-full-XXXXXXXX")
deadline=$(($(date +%s) + 43200))
cp "$source_dir"/*.py "$source_dir"/optimizer-layout.json "$run_dir/"
for mode in cl08 preflight matrix; do
  python3 -B "$run_dir/guard_large.py" "$mode" "$deadline"
done
python3 -B "$run_dir/report_large.py" "$run_dir" "$CL_MEDIUM_REPLAY"
python3 -B "$run_dir/verify_results.py" "$run_dir" "$CL_MEDIUM_REPLAY"
~~~

All twelve students start from the same pretrained Large weights. They use 40 full-weight updates at a learning rate of 0.0002, the original GPT-2-Medium selection, two orders, two seeds and three replay variants. The synthetic variant uses a separate frozen copy of the initial Large model. A full export is reloaded on CPU and verified before its directory is renamed to `final`. Interrupted runs retain their diagnostics. Resuming the same output directory requires moving any incomplete case directory aside first.

The matrix uses the same GPU placement for every arm. Checkpoints and telemetry stay in the run directory.

The paired fixed versus rolling generator experiment is described in [FEEDBACK.md](FEEDBACK.md).
