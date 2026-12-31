# Inputs and Evaluation

The evaluation set contains 4,203 held-out windows of 257 tokens. It covers Python, German Wikipedia, Dutch Wikipedia, PubMed abstracts, French Wikipedia, WikiText-103 (Web), C4, and Pile-10k. Each set has 512 windows, and Web has 619. The selection excludes windows that share exact 32-token spans with the training stream or the daily validation set.

Use this evaluation set to compare saved models. Use the daily training records to measure forgetting within a run.

## Rebuild the experiment inputs

The [Quick Start](../README.md#quick-start) uses public sources. No training windows, token archives or model weights ship with the checkout.

1. `fetch-data` downloads the [pinned shards](../recipes/gpt2-continual-v1.json), GPT-2-Medium and [benchmark documents](../experiments/run30/benchmark/manifest.json). Retry after a network interruption to reuse verified files. Include `--models medium xl` for GPT-2-XL.
2. `prepare-stream` uses the [schedule](../experiments/run30/settings.json) and checks the order of every training window against the 38 daily digests. It also generates 512 diagnostic sequences from GPT-2-Medium in FP32. These samples can vary with hardware and batch size. They affect the drift diagnostic and unigram classifier. Keep the same samples for both arms and resume.
3. `prepare-benchmark` excludes overlaps and checks the independent benchmark against its manifest. The [startup check](../experiments/run30/medium/common/verified-baseline.json) uses the smaller daily validation sets.

The [training guide](../experiments/run30/README.md) lists the GPT-2-Medium and GPT-2-XL commands for full weights and LoRA experts.

## Input layout

| Variable | Required contents |
| --- | --- |
| `CL_REFERENCE` | `run30_gpt2medium/data30_gpt2-medium_T256.pt`, `run30_gpt2medium/settings30.json` and `run30_gpt2medium/samples.pt`. |
| `CL_MODELS` | A directory with the local Hugging Face model folders for the selected runs, such as `gpt2-medium` or `gpt2-xl`. |
| `CL_BENCHMARK` | A directory containing the prepared `windows.pt`. |
| `CL_DIALOGUES` | Optional path to the [synthetic dialogue catalog](../experiments/run30/medium/continuation/dialogues.json). The GPT-2-Medium continuation profiles use the bundled catalog by default. |

## Score a checkpoint

### Full-weight models

Score the pretrained model and both training arms from the same model family. The scorer works with Hugging Face exports and safetensors model directories.

~~~bash
python3 -m swift_training.run30 score --checkpoint "$CL_MODELS/gpt2-medium" --out runs/score-base
python3 -m swift_training.run30 score \
  --checkpoint runs/medium-nodream/finetune_nodream/final --out runs/score-nodream
python3 -m swift_training.run30 score \
  --checkpoint runs/medium-free/finetune_free/final --out runs/score-free
python3 experiments/run30/benchmark/compare.py \
  runs/score-base/scores.json runs/score-nodream/scores.json runs/score-free/scores.json
~~~

For the day-75 comparison, score both continuations against the same GPT-2-Medium baseline. Use the pretrained GPT-2-XL baseline for both XL configurations.

~~~bash
python3 -m swift_training.run30 score --checkpoint runs/medium-clean75/finetune_free/hf75 --out runs/score-clean75
python3 -m swift_training.run30 score --checkpoint runs/medium-noisy75/finetune_free/final --out runs/score-noisy75
python3 -m swift_training.run30 score --checkpoint "$CL_MODELS/gpt2-xl" --out runs/score-xl-base
python3 -m swift_training.run30 score --checkpoint runs/xl-nodream/final --out runs/score-xl-nodream
~~~

### LoRA checkpoints

The GPT-2-Medium scorer reads the checkpoint to distinguish a single LoRA, centroid routing and adaptive routing. For the paired run, score `single/last.pt` and `fixed/last.pt` separately. For each five-adapter rank-16 run, use `adaptive/last.pt`.

~~~bash
python3 -m swift_training.run30 score --format medium-head \
  --model "$CL_MODELS/gpt2-medium" --checkpoint runs/run30-fixed-moe-half/adaptive/last.pt \
  --out runs/score-medium-half
python3 -m swift_training.run30 score --format medium-head \
  --model "$CL_MODELS/gpt2-medium" --checkpoint runs/run30-fixed-moe-six/adaptive/day38.pt \
  --out runs/score-medium-six38
python3 -m swift_training.run30 score --format medium-head \
  --model "$CL_MODELS/gpt2-medium" --checkpoint runs/run30-fixed-moe-six/adaptive/last.pt \
  --out runs/score-medium-six73
python3 -m swift_training.run30 score --format xl-six \
  --model "$CL_MODELS/gpt2-xl" --checkpoint runs/xl-six/adaptive/day38.pt \
  --out runs/score-xl-six
~~~

Verify the six-adapter GPT-2-Medium run reached day 73 before scoring `last.pt`. The output includes per-window scores and domain means. To check the pipeline on one window per set, pass `--smoke`. Use `--cpu` for testing without a GPU.

### Reading the results

Use `sets.<name>.nll` in each `scores.json`. Read `full_nll` for full weights, `single_full_nll` for the rank-20 adapter, `centroid_full_nll` for the rank-4 pool and `top2_full_nll` for adaptive pools. For an adapter comparison append the metric to the filename, for example `runs/score-medium-half/scores.json#top2_full_nll`. The two comparison columns refer to the second and third arguments. Use them for a no-dream control and a dream treatment respectively.

The smoke benchmark uses one window per set and cannot reproduce the published means. `compare.py` rejects it. For the full benchmark, the final three table rows are the means in the README. Changes in that table are relative to the pretrained model. The extra gain lines in the CLI compare the two improvements over baseline and report an undefined ratio when the no-dream gain is zero or negative.

### Metric definitions

- Full NLL scores all 256 next-token targets in nats per token. For automatic routing the first 15 predictions use the frozen base. The router selects experts after observing the first 16 tokens.
- Suffix NLL scores targets from token 17. All results tables use full-window CE.
- Gain is base NLL minus trained NLL. Average dataset means equally for the five trained domains, three general sets or all eight.
- Forgetting before a return is the increase in NLL since the end of the previous phase for that domain. Use daily validation for this measure and independent evaluation for paired checkpoint comparisons.
