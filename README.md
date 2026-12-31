# Continual Learning

This project investigates new approaches to continual learning. We study how continual fine-tuning on data collected during inference, including interactions with users, affects adaptation to new domains, forgetting of earlier domains, and the next-token distribution. The current experiments use self-generated replay (dreams) as a controlled test case.

## Quick Start

Choose [Granite on one GPU](experiments/granite/README.md) for a short language-switch experiment, or [GPT-2-Medium on four GPUs](#verify-the-installation) to check the original full-weight pipeline. A *day* is one block of training data. It usually takes minutes of compute.

### Requirements

| Component | Requirement |
| --- | --- |
| Host | Linux x86-64, Bash, Git and Python 3.11+ |
| Runtime | Docker with the NVIDIA Container Toolkit and a CUDA 12.6 compatible driver. The image includes Python, PyTorch and ms-swift 4.6.1. |
| Network | GitHub, container registries and Python package indexes during setup. Hugging Face for model and data downloads. No private accounts or live Wikipedia API required. |
| Storage | Allow 20 GiB for the Docker image and build space **plus** the working space below. Use a local filesystem with hard links. |
| CPU checks | Git, Bash and Python only. No GPU or Docker needed for `bash tests/checkout.sh`. |

#### Hardware and time estimates

These are planning estimates for one run at a time. GPU counts refer to the documented launch commands. The reference machine had 11 GiB per GPU. Faster hardware, available RAM and disk speed affect runtime. Allow extra time for downloads, checkpoint writes, restarts and scoring.

| Profile | GPUs | Suggested host RAM | Free working space | Approximate compute time |
| --- | ---: | ---: | ---: | --- |
| Granite, uniform and KL-prioritized | 1 | 16 GiB | 20 GiB | About 93 min per pair for days 2–3 on the previous data, plus shared day 1 and evaluation |
| GPT-2-Medium, full weights | 4 | 24 GiB | 25 GiB | One verification day with restart took 11 min without dreams or 22 min with dreams. A 38-day run took about 4 h or 10 h respectively. |
| GPT-2-Medium, clean or noisy continuation | 4 | 24 GiB | 25 GiB plus parent | About 11 h more from day 38 to day 75 |
| GPT-2-Medium, output LoRAs | 4 | 24 GiB | 20 GiB | About 5–6 h per 38-day arm, about 12 h for six adapters through day 73 |
| GPT-2-XL, full weights | 3 | 32 GiB | 65 GiB | About 10 h for 38 days in a previous full-weight run |
| GPT-2-XL, six LoRAs | 4 | 32 GiB | 30 GiB | About 13 h for 38 days |

### Clone and build

~~~bash
git clone https://github.com/mlap1n/continual-learning.git
cd continual-learning
bash tests/checkout.sh
nvidia-smi
export CL_IMAGE=continual-learning:cu126
docker build -f docker/Dockerfile -t "$CL_IMAGE" docker
docker run --rm --gpus all "$CL_IMAGE" nvidia-smi
~~~

Run the remaining commands from the repository root. Re-export the variables in a new terminal. All Docker training and scoring jobs run offline.

### Granite on one GPU

~~~bash
bash experiments/granite/run.sh check
bash experiments/granite/run.sh prepare
GPU=0 bash experiments/granite/run.sh smoke
~~~

Expect 5,824 verified windows and two short trials, one per language order. On a GTX 1080 Ti, the [smoke test](experiments/granite/README.md#expected-smoke-output) took about two minutes after preparation. The [Granite guide](experiments/granite/README.md) covers a single pair, the full study and the summary. Granite uses a fixed November 2023 Wikipedia dump. Its training and calibration inputs differ from the original study. The [previous results](docs/results/Granite-KL.md) describe that earlier selection.

### Prepare the GPT-2 inputs

Skip this section for Granite. The commands below download GPT-2-Medium, build the training stream and generate diagnostic samples on GPU 0. The independent benchmark is built on CPU. For GPT-2-XL include `--models medium xl` in the fetch command.

~~~bash
export CL_REFERENCE="$PWD/data/reference"
export CL_MODELS="$PWD/data/models"
export CL_BENCHMARK="$PWD/data/benchmark"

python3 -m swift_training.run30 fetch-data
python3 -m swift_training.run30 prepare-stream --out "$CL_REFERENCE"
python3 -m swift_training.run30 prepare-benchmark \
  --sources data/benchmark-input --external data/external --out "$CL_BENCHMARK"
python3 -m swift_training.run30 check-data
~~~

Expect `Verified 38 ordered training days` and a path ending in `benchmark/windows.pt`. Use fresh output directories for `prepare-stream` and `prepare-benchmark`. Once preparation succeeds, reuse the inputs across runs.

### Verify the installation

~~~bash
bash tests/run30_checks.sh
python3 -m swift_training.run30 score --smoke \
  --checkpoint "$CL_MODELS/gpt2-medium" --out runs/check-score
python3 -m swift_training.run30 train medium-nodream --target-day 1 --out runs/check-nodream
python3 -m swift_training.run30 train medium-free --target-day 1 --out runs/check-free
~~~

The scoring smoke test checks one window per set. Only full evaluations can be used with `compare.py`. Each one-day training check saves weights, starts a new container, restores all three replicas and repeats validation. These checks stop before day 2. They have their own output directories and do not produce final exports.

| Day-one check | Adam steps | Mean daily CE | Teacher KL |
| --- | ---: | ---: | ---: |
| No dreams | 114 | 3.430648 | 0.218572 |
| Dreams | 388 | 3.330816 | 0.010459 |

Look for `"exact_state": true` and near-zero CE errors in `resume-check.json`. The [reference measurements](docs/results/GPT-2-Medium-reproduction.md) use 1,024 daily validation windows. Hardware variation can affect the measurements.

### Run full experiments

Run these sequentially for the full 38-day comparison. See [training profiles](experiments/run30/README.md) for 75-day continuations, expert pools and GPT-2-XL.

~~~bash
python3 -m swift_training.run30 train medium-nodream --out runs/medium-nodream
python3 -m swift_training.run30 train medium-free --out runs/medium-free
~~~

### Evaluate and compare

Score all three models on the same 4,203 independent windows. The comparison prints per-set CE and the three means used in the results table.

~~~bash
python3 -m swift_training.run30 score --checkpoint "$CL_MODELS/gpt2-medium" --out runs/score-base
python3 -m swift_training.run30 score \
  --checkpoint runs/medium-nodream/finetune_nodream/final --out runs/score-nodream
python3 -m swift_training.run30 score \
  --checkpoint runs/medium-free/finetune_free/final --out runs/score-free
python3 experiments/run30/benchmark/compare.py \
  runs/score-base/scores.json runs/score-nodream/scores.json runs/score-free/scores.json
~~~

Expected eight-set CE is **3.4228** for the base, **3.3739** without dreams and **3.1271** with dreams. See [checkpoint scoring](docs/benchmark.md#score-a-checkpoint) for other profiles and metric names.

### Outputs and recovery

| Path | Contents |
| --- | --- |
| `data/models/`, `data/external/` | Downloaded models and shared source files |
| `data/reference/`, `data/benchmark/`, `data/granite-kl-v3/` | Rebuilt GPT-2 stream, independent benchmark and Granite inputs |
| `runs/medium-free/` or `runs/medium-nodream/` | Run protocol, container log and status |
| `runs/medium-*/finetune_*/` | `records.json`, `progress.json`, rolling `last.pt`, restart checks for one-day jobs and `final/` for full jobs |
| `runs/score-*/scores.json` | Independent CE by set and window |
| `runs/granite-kl-v3/<direction>-<seed>/` | Shared day-one checkpoint, B/K checkpoints and paired `result.json` |

After interruption, check that `last.pt` exists. Repeat the same GPT-2 command with `--resume`, keeping the code, image, inputs, paths, flags and GPU order unchanged.

~~~bash
python3 -m swift_training.run30 train medium-free --out runs/medium-free --resume
~~~

Granite resumes completed days when you repeat the same training command. Keep outputs from earlier data versions separate.

### Troubleshooting

| Symptom | Action |
| --- | --- |
| HTTP 429 or interrupted download | Wait for the rate limit to clear. Repeat `fetch-data` or Granite `prepare`. Verified downloads are reused. |
| Digest mismatch | Check the named file and the pinned revision. Move the suspect file aside and retry. If it persists, report the failing source and commit. |
| Existing output directory | For a new job choose a fresh path. Preserve the previous run. For an interrupted training job use the recovery instructions above. |
| CUDA out of memory | Check `nvidia-smi` for busy GPUs and free VRAM. Use the documented GPU count. Run one job at a time. CPU scoring is available with `--cpu`. |
| Docker cannot see GPUs | Verify the driver and NVIDIA Container Toolkit with the Docker command above. |
| `compare.py` rejects scores | Use separate output paths and score all three models without `--smoke`. |
| Medium LoRA launcher exits early | It checks GPU availability and host headroom and enforces a 12-hour deadline including resume. See the [profile notes](experiments/run30/README.md). |

## Results

**GPT-2-Medium** reached a mean cross-entropy (CE) of **3.1271** with dreams and **3.3739** without dreams after 38 days. On the three general sets, CE rose by 1.3555% with dreams and 8.2019% without dreams relative to baseline. See [full weights](docs/results/GPT-2-Medium-full-weights.md) and [LoRA experts](docs/results/GPT-2-Medium-moe-lora.md).

**[GPT-2-XL](docs/results/GPT-2-XL.md)** reached a mean CE of **2.9276** with full-weight training without dreams and **3.0593** with six routed LoRAs and dreams. The LoRA run reduced CE by **5.8675%** on the five trained domains and **0.2723%** on the three general sets relative to the pretrained model. A repeat with seed 0 reproduced all eight scores. The two training methods differ in both trainable weights and replay, so the comparison cannot isolate the effect of dreams.

**[Granite 3.1 1B](docs/results/Granite-KL.md)** was tested in six paired runs on the earlier Wikipedia selection. The new dump-based protocol requires a new measurement. On day 3, mean first-language KL relative to day 1 was **0.01900** with uniform replay and **0.01702** with KL-prioritized replay (−10.4%). Mean training time including generation and scoring was **39.9** and **52.7 minutes** respectively for days 2 and 3 combined.

### Benchmark summary

The GPT-2 table averages [dataset scores](docs/figures/dataset-changes.svg) with equal weight. Lower CE is better. Each cell shows CE in nats per token, the change from the model baseline (Δ CE) and 100 × Δ CE / baseline CE.

Teal (−) indicates improvement and orange (+) indicates deterioration. Bold marks the lowest CE per model and column on the [independent benchmark](docs/benchmark.md), including the baseline. Adaptive routing uses the top-2 mixture.

Historical Run 30 used its own day-0 baseline and older evaluation windows. Fifteen windows shared an exact 32-token span with training data. This reference is excluded from the ranking.

![Mean cross-entropy and change from baseline for five trained domains, three general sets and all eight sets](docs/tables/overview.svg)

<details>
<summary>Show numerical values</summary>

| Experiment | Five trained domains | Three general sets | All eight sets |
| --- | ---: | ---: | ---: |
| GPT-2-Medium baseline | 3.4825 | **3.3233** | 3.4228 |
| GPT-2-Medium (full weights, dreams, day 38) | **2.9823**<br>−0.5002 (−14.3632%) | 3.3684<br>+0.0450 (+1.3555%) | **3.1271**<br>−0.2957 (−8.6401%) |
| GPT-2-Medium (historical Run 30, dreams, day 38, seed 0) | 2.9087<br>−0.6490 (−18.2423%) | 3.3614<br>+0.0302 (+0.9072%) | 3.0785<br>−0.3943 (−11.3539%) |
| GPT-2-Medium (full weights, no dreams, day 38) | 3.2407<br>−0.2419 (−6.9450%) | 3.5959<br>+0.2726 (+8.2019%) | 3.3739<br>−0.0489 (−1.4301%) |
| GPT-2-Medium (full weights, clean, day 75) | 3.0810<br>−0.4016 (−11.5310%) | 3.4674<br>+0.1441 (+4.3374%) | 3.2259<br>−0.1969 (−5.7534%) |
| GPT-2-Medium (full weights, dialogue noise, day 75) | 3.0814<br>−0.4011 (−11.5185%) | 3.4728<br>+0.1495 (+4.4987%) | 3.2282<br>−0.1946 (−5.6866%) |
| GPT-2-Medium (single rank-20 LoRA) | 3.2953<br>−0.1873 (−5.3774%) | 3.3708<br>+0.0475 (+1.4285%) | 3.3236<br>−0.0992 (−2.8994%) |
| GPT-2-Medium (five rank-4 LoRAs) | 3.4133<br>−0.0693 (−1.9892%) | 3.3253<br>+0.0020 (+0.0595%) | 3.3803<br>−0.0426 (−1.2433%) |
| GPT-2-Medium (five rank-16 LoRAs, traffic quotas) | 3.2892<br>−0.1933 (−5.5502%) | 3.3640<br>+0.0407 (+1.2243%) | 3.3173<br>−0.1055 (−3.0836%) |
| GPT-2-Medium (five rank-16 LoRAs, uniform quotas) | 3.3021<br>−0.1805 (−5.1819%) | 3.3243<br>+0.0010 (+0.0311%) | 3.3104<br>−0.1124 (−3.2839%) |
| GPT-2-Medium (five rank-16 LoRAs, 50/50 quotas) | 3.2962<br>−0.1864 (−5.3511%) | 3.3301<br>+0.0068 (+0.2042%) | 3.3089<br>−0.1139 (−3.3284%) |
| GPT-2-Medium (six rank-16 LoRAs, day 38) | 3.2994<br>−0.1832 (−5.2593%) | 3.3540<br>+0.0307 (+0.9243%) | 3.3199<br>−0.1030 (−3.0079%) |
| GPT-2-Medium (six rank-16 LoRAs, day 73) | 3.3047<br>−0.1778 (−5.1063%) | 3.4227<br>+0.0994 (+2.9907%) | 3.3489<br>−0.0739 (−2.1582%) |
| GPT-2-XL baseline | 3.2085 | 3.1331 | 3.1802 |
| GPT-2-XL (full weights, no dreams, day 38) | **2.8196**<br>−0.3888 (−12.1190%) | **3.1076**<br>−0.0255 (−0.8134%) | **2.9276**<br>−0.2526 (−7.9422%) |
| GPT-2-XL (six routed LoRAs, day 38) | 3.0202<br>−0.1883 (−5.8675%) | 3.1245<br>−0.0085 (−0.2723%) | 3.0593<br>−0.1209 (−3.8004%) |

</details>

<details>
<summary>Compare changes across individual datasets</summary>

![Percentage change in CE by dataset for the 13 independently scored checkpoints](docs/figures/dataset-changes.svg)

</details>

## License

The project code is licensed under the [Apache License 2.0](LICENSE). Model weights and datasets are downloaded separately and remain subject to their respective terms.
