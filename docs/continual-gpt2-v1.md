# GPT-2 continual learning protocol v1

The CL-03/04/05 studies use a reconstructed GPT-2 training snapshot and a 38-day schedule.

## Inputs

[The versioned protocol](../recipes/gpt2-continual-v1.json) pins the model and tokenizer revisions, exact source shards, fields, splits, day order, optimizer settings, arms and seeds. The input manifest for the accepted snapshot is [recorded in Git](../recipes/gpt2-continual-v1.manifest.json). Set `CL_RECONSTRUCTED_DATA` to the prepared snapshot directory.

The reconstructed snapshot is `gpt2-rebuild-20261127-v1`.

| Source group | Domain windows | Fixed evaluation windows |
| --- | ---: | ---: |
| Python code | 9,600 | 128 |
| German Wikipedia | 6,720 | 128 |
| Dutch Wikipedia | 2,880 | 128 |
| PubMed abstracts | 4,480 | 128 |
| French Wikipedia | 640 | 128 |
| WikiText-103 validation, C4 validation and The Pile probe | — | 384 |
| Total | 24,320 | 1,024 |

The additional general.jsonl stream has 1,024 WikiText-103 training windows for dream diagnostics.

## Snapshot format and leakage checks

Each JSONL row has input_ids with 257 tokens and documents with zero-based source row IDs. GPT-2 predicts 256 next tokens. The builder concatenates source documents with EOS and drops the final short window. For WikiText, it joins blocks of 500 source lines before tokenization and records the first source line of each block.

For each domain, the first 128 packed windows form the fixed evaluation set. The last source document touched by that set is excluded completely from the domain pool. Across all five pools, the audit rejects repeated full windows and checks every offset for exact 32-token spans shared with any of the eight fixed evaluation sets. The builder samples clean candidates with a fixed Python RNG.

Daily held-out windows are taken from each day's 640-window allocation with an independent seed. A day uses a unique range from each domain, and the 32 daily held-out indices are excluded from its text steps. The exact 32-token overlap check applies to the fixed evaluation sets. The daily probes use their own index-disjoint split.

## Schedule and evaluation

| Arm | Text steps | Dream steps |
| --- | ---: | ---: |
| finetune_nodream | 114 overnight | 0 |
| finetune_free | 114 overnight | 114 interleaved + 160 block |
| day_whole_morning_evening_once | 38 on arrival + 76 in the evening | 114 interleaved + 160 block |
| once_nodream | 38 on arrival + 76 in the evening | 0 |

A dream arm generates 2,048 training dreams per day and uses 64 separate dreams to measure anchor drift. Dream windows contain 129 tokens after removing 16 burn-in tokens. The top-32 teacher probabilities remain exact and the learner distributes their residual mass in proportion to its own detached probabilities on the tail.

The schedule also covers the historical dawn and EMA variants with their optional shuffled repeats. Repeats may only sample windows that have arrived. The EMA split allocates 160 block steps across 10 microsleeps and uses a time constant of 776 successful steps. Tests use a seeded CPU tiny GPT-2 and assert that live and cached teacher targets agree.

Report cross-entropy in nats per predicted token on each fixed evaluation set, initial-to-end acquisition in the first standalone phase, forgetting to just before return and at stream end, and web drift from day zero. Measure teacher and original-model KL, dream quality, per-phase wall time and peak GPU memory. Record within-day probes at arrivals 10/19/29 and around the evening passes where applicable. Use the same snapshot and the same seeds across arms.

## Prepare the dataset

Run the following from the repository root. These commands use the public-source data recipe and the pinned GPT-2-Medium model.

~~~
export CL_IMAGE=continual-learning:cu126
export CL_MODELS="$PWD/data/models"
export CL_RECONSTRUCTED_DATA="$PWD/data/continual/gpt2-rebuild-20261127-v1"
python3 -m swift_training.run30 fetch-models
docker build -f docker/Dockerfile -t "$CL_IMAGE" docker
mkdir -p .cache/continual data/continual
docker run --rm --user "$(id -u):$(id -g)" \
  --env HF_HOME=/cache/hf --env TOKENIZERS_PARALLELISM=false \
  --mount type=bind,src="$PWD",dst=/project,readonly \
  --mount type=bind,src="$PWD/.cache/continual",dst=/cache \
  --mount type=bind,src="$PWD/data/continual",dst=/data \
  --mount type=bind,src="$CL_MODELS/gpt2-medium",dst=/tokenizer,readonly \
  --workdir /project --entrypoint python "$CL_IMAGE" \
  -B -m swift_training.continual_prepare recipes/gpt2-continual-v1.json \
  /data/gpt2-rebuild-20261127-v1 --tokenizer /tokenizer

python3 -B -m swift_training.continual_prepare recipes/gpt2-continual-v1.json \
  "$CL_RECONSTRUCTED_DATA" --verify
python3 -B -m unittest discover -s tests -v
docker run --rm --network none --user "$(id -u):$(id -g)" --env PYTHONPATH=/project \
  --mount type=bind,src="$PWD",dst=/project,readonly --workdir /project \
  --entrypoint python "$CL_IMAGE" \
  -B tests/continual_model_checks.py -v
~~~

## Single-GPU runner

Set the paths in the [root README](../README.md) and use the native plan and run commands. The GPT-2 continual recipe runs offline on one card. The preset uses one day, full FP32 weights, Adam at the protocol learning rate and zero dropout. Micro-batching limits the size of each forward pass while preserving the protocol's optimizer batch and clipping once per update.

Resolve the 355M model and the fixed stream without starting training.

~~~
python3 -B -m swift_training plan gpt2-continual \
  --model "$CL_MODELS/gpt2-medium" \
  --train "$CL_RECONSTRUCTED_DATA" --gpus 2 --days 1
~~~

Use the model and tokenizer revisions specified by the protocol. Pass --tokenizer if they are in separate directories. --benchmark also samples driver memory. The runner synchronizes each measured GPU phase.

Outputs include the host run.json, a train.log, and output/report.json with daily phase times, evaluation, probe results, KL and peak memory. The day reports contain the values needed for later stream-level acquisition and forgetting comparisons. Step timings are recorded in output/telemetry-rank0.jsonl. The continually updated EMA arm scores each selected dream with its current teacher. The fixed-anchor arms cache the teacher's top-k targets before the first update of the day.

Each finished day publishes output/checkpoints/day-NNNN with the learner, Adam, random states, optional EMA and report history. After the checkpoint and day report are published, the runner keeps the two most recent completed checkpoints in that run directory. The final output/export directory is saved separately. A resumed run writes to a new output directory and mounts its source checkpoint read-only. An interrupted day is replayed from the preceding complete checkpoint. Use --stop-after-day to pause cleanly after a checkpoint. Then use a new --out path and pass the completed checkpoint directory to --resume. --days is the total target day, including days already completed. Resume with the same model, tokenizer, data snapshot, protocol, arm, seed, micro-batch, image, and GPU selection. Final weights and tokenizer are exported together under output/export. Passing the final day's checkpoint with the same --days recreates the export without another optimizer step.

For a two-day synthetic resume check in Docker, use the following commands. They compare the full run with a paused and resumed run, check rejection after changing the seed, and compare a recovered export with the original.

~~~
bash tests/continual_resume.sh cpu
bash tests/continual_resume.sh 2 day_whole_ema_2day
~~~

Exercise checkpoint retention with a five-day synthetic fixture and an interruption after day 3. The test restores from both retained checkpoints and compares the final weights, optimizer and random states against the uninterrupted run.

~~~
bash tests/continual_resume.sh 2 day_whole_ema_2day 5 3
~~~

## Run the CL-05 GPT-2-Medium matrix

The original matrix uses seeds 0 and 1, three arms, 38 days, FP32 and micro-batches of two. This example runs the six cases sequentially on physical GPU 0. To continue a case, pass `--resume` pointing to its latest complete day directory and choose a new output directory.

~~~bash
dataset="$CL_RECONSTRUCTED_DATA"
for seed in 0 1; do
  for arm in finetune_free day_whole_morning_evening_once finetune_nodream; do
    python3 -m swift_training run gpt2-continual --model "$CL_MODELS/gpt2-medium" \
      --train "$dataset" --arm "$arm" --seed "$seed" --days 38 --micro-batch 2 \
      --gpus 0 --out "runs/cl05-$arm-s$seed"
  done
done
~~~

For CL-04, use the same command with the pilot's `--days`, `--arm`, and `--seed`. Select the locally pinned GPT-2 Small snapshot when reproducing the Small control. The same [fresh benchmark scorer](benchmark.md#score-a-checkpoint) accepts the final `output/export` directory from each case.
