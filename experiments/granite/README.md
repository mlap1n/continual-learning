# Granite 3.1 1B | KL-prioritized dreams

[Results](../../docs/results/Granite-KL.md) · [Project overview](../../README.md)

Compare uniform replay (B) with KL-prioritized replay (K) after a switch between Dutch and German. The two methods share the first day of training. This experiment runs independently of the GPT-2 profiles.

## Run

Use Linux, Docker and the NVIDIA Container Toolkit. Training uses one GPU, tested with 11 GiB of VRAM. Allow about 15 GiB of free disk space in addition to the Docker image. Run these commands from the repository root.

~~~bash
export CL_IMAGE=continual-learning:cu126
docker build -f docker/Dockerfile -t "$CL_IMAGE" docker
bash experiments/granite/run.sh check
bash experiments/granite/run.sh prepare
GPU=0 bash experiments/granite/run.sh smoke
~~~

`check` runs CPU tests. `prepare` downloads the pinned [Granite model](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-base) and the English validation sources, then verifies all 5,824 token windows. Subsequent steps run offline. `smoke` tests calibration, training, checkpoint loading and scoring with reduced batches and short dreams. Its output stays in the temporary container.

~~~bash
# One pair, Dutch on day 1 and German on days 2 and 3
GPU=0 bash experiments/granite/run.sh train --direction nl-de --seed 0

# Complete both directions and all three seeds on the same GPU
GPU=0 bash experiments/granite/run.sh train
bash experiments/granite/run.sh summary
~~~

Use `--direction nl-de` or `--direction de-nl` and `--seed 0`, `1` or `2` to select a subset. Rerunning training resumes from completed days. Each pair writes `switch.pt`, one checkpoint per method for days 2 and 3, and `result.json` under `runs/granite-kl/<direction>-<seed>/`. The summary requires all six pairs. It averages day 3 metrics and work time for days 2 and 3. Each method counts the cost of generating the shared day 2 pool once.

## Protocol

| Setting | Value |
| --- | --- |
| Trainable weights | One native feed-forward expert in each layer from 12 to 23, 18,874,368 parameters total. Routers and all other weights stay frozen. |
| Expert selection | On 64 calibration windows per language, compute mean routing weight per expert. In each layer choose the expert with the highest minimum across the two languages. |
| Optimizer | Adam, FP32, constant learning rate 1e-5, gradient norm clipped to 1.0 |
| Real text | 608 fresh windows per day, 256 predictions per window, three shuffled passes, batch size 16, microbatch size 4 |
| Day 1 | 114 text updates. Save the selected weights and Adam state for both methods. |
| Days 2 and 3 | Alternate 114 text and 114 dream updates, then perform 160 additional dream updates. |
| Evaluation | Day 1 and day 3 on 512 held-out windows each from Dutch and German Wikipedia, WikiText-103 and C4 |

Before updating on each new day, generate 2,048 training dreams and set aside 64 diagnostic dreams. Start from a random non-special token, sample at temperature 1, discard 16 generated tokens and retain 129 tokens for 128 predictions. Cache the teacher's top 32 probabilities and the remaining mass in one extra bin. Both methods minimize forward KL from this teacher to the student during replay.

- **B** samples 16 dreams uniformly.
- **K** samples four uniformly and 12 in proportion to each dream's mean token KL. If too few positive scores remain, fill the batch uniformly. Recompute the priorities at the following counts of completed (text, dream) updates — (1, 0), (38, 38), (76, 76), (114, 114) and (114, 194).

Each batch uses distinct dreams. Each dream can appear at most five times per day. Evaluation measures KL over the full vocabulary on held-out text, using day 1 as the reference.

## Data

[windows.json](windows.json) pins the model, document IDs and offsets. Preparation retrieves 4,800 windows from [Dutch](https://nl.wikipedia.org/) and [German](https://de.wikipedia.org/) Wikipedia first revisions via the MediaWiki API. The container downloads the pinned parser from PyPI. The final token digest is mandatory.

The public reconstruction replaces 21 windows from 10 unavailable revisions within the same language and split. This affects 16 training windows and five evaluation windows. Calibration is unchanged. The published Granite numbers refer to the earlier selection. Exact replication of that selection is unavailable.

`prepare` reconstructs the remaining 1,024 windows from the pinned [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext) and [C4](https://huggingface.co/datasets/allenai/c4) validation files. Prepared inputs live in `data/granite-kl-v2/`. The model and source downloads use `data/models/` and `data/external/`.
