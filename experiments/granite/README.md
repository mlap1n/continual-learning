# Granite 3.1 1B | KL-prioritized dreams

[Results](../../docs/results/Granite-KL.md) · [Project overview](../../README.md)

Compare uniform replay (B) with KL-prioritized replay (K) after a switch between Dutch and German. The two methods share the first day of training. This experiment runs independently of the GPT-2 profiles.

## Run

Use Linux, Docker and the NVIDIA Container Toolkit. Training uses one GPU, tested with 11 GiB of VRAM. Allow about 20 GiB of free disk space in addition to the Docker image. Run these commands from the repository root.

~~~bash
export CL_IMAGE=continual-learning:cu126
docker build -f docker/Dockerfile -t "$CL_IMAGE" docker
bash experiments/granite/run.sh check
bash experiments/granite/run.sh prepare
GPU=0 bash experiments/granite/run.sh smoke
~~~

`check` runs CPU tests. `prepare` downloads the pinned [Granite model](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-base) and the pinned Wikimedia, WikiText and C4 files, then verifies all 5,824 token windows. Subsequent steps run offline. `smoke` tests calibration, training, checkpoint loading and scoring with reduced batches and short dreams. By default it runs both directions with seed 0. Append `--direction nl-de` for one direction. Its output stays in the temporary container. Expect two rows per direction and a final success message. Run `GPU=0 bash experiments/granite/run.sh calibrate` to print the expert choices without updating any weights.

~~~bash
# One pair, Dutch on day 1 and German on days 2 and 3
GPU=0 bash experiments/granite/run.sh train --direction nl-de --seed 0

# Complete both directions and all three seeds on the same GPU
GPU=0 bash experiments/granite/run.sh train
bash experiments/granite/run.sh summary
~~~

Use `--direction nl-de` or `--direction de-nl` and `--seed 0`, `1` or `2` to select a subset. Rerunning training resumes from completed days. Each pair writes `switch.pt`, one checkpoint per method for days 2 and 3, and `result.json` under `runs/granite-kl-v3/<direction>-<seed>/`. The summary requires all six pairs. It averages day 3 metrics and work time for days 2 and 3. Each method counts the cost of generating the shared day 2 pool once.

## Expected smoke output

On a GTX 1080 Ti with seed 0, calibration selected experts `[11, 28, 7, 10, 12, 8, 4, 21, 8, 18, 5, 30]` in layers 12 through 23. The two-direction test takes about two minutes after preparation. It ends with `Smoke checks passed for 2 pair(s)`.

| Language order | First-language KL, B | First-language KL, K |
| --- | ---: | ---: |
| Dutch to German | 0.001280 | 0.001277 |
| German to Dutch | 0.000861 | 0.000858 |

These are pipeline checks on four evaluation windows per set, with one text update per day, 32 short training dreams per replay day and two replay updates per replay day. Hardware can affect rounding. Use the full six-pair study to estimate treatment effects.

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

Version 3 replaces live Wikipedia lookups with [Wikimedia Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa) at revision `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`. Only shard 0 of each November 2023 partition (`20231101.nl`, `20231101.de`) is required. [windows.json](windows.json) pins the sources, hashes, article IDs, zero-based window offsets, token digest and calibrated experts. The registry stores no article text or token arrays.

- Each language contributes 64 calibration, 1,824 training and 512 evaluation windows. Each comes from a distinct article within that language. The [selection procedure](wikipedia.py) orders the first 32,768 articles per shard by a hash of language and article ID. It tokenizes up to 8,192 characters, selects one of the first four complete 257-token windows and excludes low-diversity text, special tokens and exact 32-token overlaps with previously selected windows, including English evaluation windows.
- The other 1,024 held-out windows use the original pinned [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext) and [C4](https://huggingface.co/datasets/allenai/c4) sources. Each has 512 windows.
- `prepare` verifies every source file and the ordered tokens. Repeating it validates existing inputs. To rebuild offline from the verified downloads, move `data/granite-kl-v3/windows.pt` aside and rerun `prepare`. Never mix older checkpoints with this protocol.

This measures adaptation to the selected language streams. The 2023 articles may have been seen during pretraining. The [previous study](../../docs/results/Granite-KL.md) used different articles and a different calibration set. Its numbers are historical context only.
