# Training Profiles

Set the input paths in the [quick start](../../README.md#quick-start). Use a new output directory for each run. `records.json` contains the daily evaluation. See [Inputs and evaluation](../../docs/benchmark.md) for scoring commands.

The [replay runtime](replay_runtime.py) handles window selection, dream sampling and distillation. After preparing the inputs, run `bash tests/run30_checks.sh` from the repository root for offline CPU checks. To resume an existing run, use the code revision that created its checkpoint. The launcher checks the code and input files before resuming.

The legacy CPU audit in `cpu_runner.py` and `local-cpu/` depends on unpublished historical audit files. Use `tests/run30_checks.sh` and the one-day verification below to check a fresh checkout.

## Full-weight GPT-2-Medium

For a [one-day verification](../../docs/results/GPT-2-Medium-reproduction.md), add `--target-day 1` to each command below. After saving day 1 the launcher restarts each worker in a new container. It compares all three replicas, Adam state, random generators and memory stores with the checkpoint and repeats validation. See `finetune_*/resume-check.json` in the output directory. The verification stops before day 2 and does not export a final model. Use separate output paths for full training.

Both 38-day runs use seed 0, FP32 Adam, 114 text updates per day, a batch of 16 windows and three training replicas (6+5+5). The fourth GPU generates dreams or computes base-model diagnostics. The dream arm generates 2,048 windows from each day's pre-update checkpoint and adds 274 distillation steps. The no-dream arm generates a small diagnostic sample for KL only.

~~~bash
python3 -m swift_training.run30 train medium-free --out runs/medium-free
python3 -m swift_training.run30 train medium-nodream --out runs/medium-nodream
~~~

Both workers write a rolling daily checkpoint and an independently verified Hugging Face export under `finetune_free/final` or `finetune_nodream/final`. The launcher handles the historical restart after day 1. After an interruption use the same command with `--resume`. Before extending the stream, preserve the day-38 output and give each continuation a new directory.

~~~bash
parent="$PWD/runs/medium-free/finetune_free"
python3 -m swift_training.run30 train medium-clean --parent "$parent" --target-day 75 --out runs/medium-clean75
python3 -m swift_training.run30 train medium-noisy --parent "$parent" --target-day 75 --out runs/medium-noisy75
~~~

Both continuations start from the same `last.pt` and `checkpoint.json`. The noisy branch uses the bundled [dialogues](medium/continuation/dialogues.json) to replace about 10% of eligible windows in the first block of each domain during the second cycle. Days 66–75 use clean text.

## GPT-2-Medium LoRA experts

One GPU trains output-head adapters while three generate dreams. Run each command separately. The first command trains the single rank-20 and five rank-4 configurations in sequence.

~~~bash
mkdir -p runs
moe=experiments/run30/fixed_moe/launch.py
python3 "$moe" runs/run30-fixed-moe-paired --gpu 0 1 2 3 --seed 0 --arm both
python3 "$moe" runs/run30-fixed-moe-traffic --gpu 0 1 2 3 --seed 0 --arm adaptive
python3 "$moe" runs/run30-fixed-moe-uniform --gpu 0 1 2 3 --seed 0 --arm adaptive --uniform-dreams
python3 "$moe" runs/run30-fixed-moe-half --gpu 0 1 2 3 --seed 0 --arm adaptive --half-uniform-dreams
python3 "$moe" runs/run30-fixed-moe-six --gpu 0 1 2 3 --seed 0 --arm adaptive \
  --half-uniform-dreams --base-dreams --base-lora --stop-after 73
~~~

The paired and five-adapter runs end on day 38. The six-adapter run preserves `adaptive/day38.pt` and stops after 73 days, with the last completed day in `adaptive/last.pt`. Check the saved day before scoring. The launcher has a 12-hour deadline that also applies to `--resume`. The `--stop-after` count applies to the remaining days of each invocation.

For text updates the domain label selects the adapter. At inference the router uses a 16-token prefix. Under the 50/50 policy, half of 2,048 dream slots follow router traffic. The other half is split evenly among eligible teachers. With six adapters, 171 slots and 23 updates go to frozen-base dreams each day.

## GPT-2-XL

Download the extra model if the quick start prepared only GPT-2-Medium. Use separate output paths for the two runs.

~~~bash
python3 -m swift_training.run30 fetch-models --models xl --out "$CL_MODELS"
python3 -m swift_training.run30 train xl-nodream --out runs/xl-nodream
python3 -m swift_training.run30 train xl-six --out runs/xl-six
~~~

Both profiles use seed 0 and 38 days with 114 text updates per day.

| Profile | Training | Checkpoint for scoring |
| --- | --- | --- |
| `xl-nodream` | Three FSDP learners, FP32 Adam at `3e-6`, three passes per day | `runs/xl-nodream/final` |
| `xl-six` | Six routed rank-16 output-head adapters, Adam at `4e-4`, 50/50 dream quotas, one learner and three generators | `runs/xl-six/adaptive/day38.pt` |

The full-weight run saves a rolling checkpoint every four days and the adapter run saves one daily. To resume, repeat the original command with `--resume`. Start a new directory when changing the training protocol.
