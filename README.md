# Continual Learning

This project investigates new approaches to continual learning. We study how continual fine-tuning on data collected during inference, including interactions with users, affects adaptation to new domains, forgetting of earlier domains, and the next-token distribution. The current experiments use self-generated replay (dreams) as a controlled test case.

## Quick Start

### Requirements

| Component | Requirement |
| --- | --- |
| Host OS | Linux |
| Host Python | Python 3.11 or later |
| Containers | Docker and the NVIDIA Container Toolkit |
| Training runtime | ms-swift 4.6.1 and CUDA 12.6 in the project image |
| GPUs | Four NVIDIA GPUs for the default GPT-2-Medium profile or one for Granite |
| Network | Hugging Face for GPT-2 and Granite, plus Wikipedia and PyPI for Granite |

For the single-GPU language switch, follow the [Granite training guide](experiments/granite/README.md). The GPT-2 steps below are independent.

### Prepare the GPT-2 inputs

Run from the repository root. Download the pinned model and source documents, reconstruct the training stream and generate diagnostic samples on one GPU. The independent benchmark is built on CPU. Use new output directories for both preparation steps.

~~~bash
export CL_REFERENCE="$PWD/data/reference"
export CL_MODELS="$PWD/data/models"
export CL_BENCHMARK="$PWD/data/benchmark"
export CL_IMAGE=continual-learning:cu126

python3 -m swift_training.run30 fetch-data
docker build -f docker/Dockerfile -t "$CL_IMAGE" docker
python3 -m swift_training.run30 prepare-stream --out "$CL_REFERENCE"
python3 -m swift_training.run30 prepare-benchmark \
  --sources data/benchmark-input --external data/external --out "$CL_BENCHMARK"
python3 -m swift_training.run30 check-data
~~~

### Compare training with and without dreams

~~~bash
python3 -m swift_training.run30 train medium-free --out runs/medium-free
python3 -m swift_training.run30 train medium-nodream --out runs/medium-nodream
~~~

See [checkpoint scoring](docs/benchmark.md#score-a-checkpoint) and the [training guide](experiments/run30/README.md) for the other profiles. To include GPT-2-XL, add `--models medium xl` to the `fetch-data` command.

## Results

**GPT-2-Medium** reached a mean cross-entropy (CE) of **3.1271** with dreams and **3.3739** without dreams after 38 days. On the three general sets, CE rose by 1.3555% with dreams and 8.2019% without dreams relative to baseline. See [full weights](docs/results/GPT-2-Medium-full-weights.md) and [LoRA experts](docs/results/GPT-2-Medium-moe-lora.md).

**[GPT-2-XL](docs/results/GPT-2-XL.md)** reached a mean CE of **2.9276** with full-weight training without dreams and **3.0593** with six routed LoRAs and dreams. The LoRA run reduced CE by **5.8675%** on the five trained domains and **0.2723%** on the three general sets relative to the pretrained model. A repeat with seed 0 reproduced all eight scores. The two training methods differ in both trainable weights and replay, so the comparison cannot isolate the effect of dreams.

**[Granite 3.1 1B](docs/results/Granite-KL.md)** was tested in six paired runs. On day 3, mean first-language KL relative to day 1 was **0.01900** with uniform replay and **0.01702** with KL-prioritized replay (−10.4%). Mean training time including generation and scoring was **39.9** and **52.7 minutes** respectively for days 2 and 3 combined.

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
