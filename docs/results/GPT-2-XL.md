# GPT-2-XL

[All results](../../README.md#results) · [Training commands](../../experiments/run30/README.md) · [Evaluation protocol](../benchmark.md)

We study continual learning from data that can include user interactions during inference. These experiments use self-generated replay (dreams) as a controlled test.

The tables report full-window cross-entropy (CE) in nats per token on 4,203 independent windows. Each dataset has equal weight. Δ CE is the change from the pretrained model and Δ % divides that change by baseline CE and multiplies by 100. Lower is better. The daily curves use the training archive’s validation windows. Their endpoint values can differ from the independent scores.

## Training parameters

| Parameter | Full weights, no dreams | Six routed LoRAs, dreams |
| --- | --- | --- |
| Trainable weights | All 1.56B parameters | Six rank-16 output-head adapters |
| Optimizer | FP32 Adam | Adam |
| Learning rate | `3e-6` | `4e-4` |
| Seed | 0 | 0 |
| Schedule | 38 days | 38 days |
| Global batch | 16 windows | 16 windows |
| Text passes per day | 3 | 3 |
| Updates per day | 114 text | 114 text + 274 dream |
| Total updates | 4,332 | 14,744 |

## Independent benchmark

Both configurations improved on the baseline of **3.1802** across all eight sets. Full-weight training reached **2.9276** and six routed adapters reached **3.0593**. Full-weight training had lower mean CE on both the trained domains and the general sets. The runs differ in trainable parameters, learning rate and replay budget, so they cannot isolate the effect of dreams.

![GPT-2-XL baseline, full weights without dreams and six routed LoRAs at day 38](../tables/xl-overview.svg)

<details>
<summary>Show numerical values</summary>

| Dataset | GPT-2-XL<br>Base CE | GPT-2-XL<br>no dreams | GPT-2-XL<br>six routed |
| --- | ---: | ---: | ---: |
| Python | 2.3826 | 1.5705<br>−0.8121 (−34.0837%) | 1.8484<br>−0.5341 (−22.4186%) |
| German | 3.5797 | 3.1198<br>−0.4600 (−12.8494%) | 3.4390<br>−0.1408 (−3.9331%) |
| Dutch | 4.0104 | 3.5667<br>−0.4437 (−11.0629%) | 3.8210<br>−0.1894 (−4.7231%) |
| PubMed | 2.5787 | 2.5912<br>+0.0124 (+0.4818%) | 2.5880<br>+0.0092 (+0.3569%) |
| French | 3.4908 | 3.2499<br>−0.2409 (−6.9000%) | 3.4047<br>−0.0861 (−2.4672%) |
| Web | 3.2428 | 3.3006<br>+0.0578 (+1.7810%) | 3.2715<br>+0.0287 (+0.8852%) |
| C4 | 3.2115 | 3.2387<br>+0.0272 (+0.8473%) | 3.2330<br>+0.0215 (+0.6701%) |
| Pile | 2.9449 | 2.7835<br>−0.1614 (−5.4813%) | 2.8691<br>−0.0758 (−2.5747%) |
| **Five trained domains** | 3.2085 | 2.8196<br>−0.3888 (−12.1190%) | 3.0202<br>−0.1883 (−5.8675%) |
| **Three general sets** | 3.1331 | 3.1076<br>−0.0255 (−0.8134%) | 3.1245<br>−0.0085 (−0.2723%) |
| **All eight sets** | 3.1802 | 2.9276<br>−0.2526 (−7.9422%) | 3.0593<br>−0.1209 (−3.8004%) |

</details>

## Training dynamics

![Daily validation CE for the two GPT-2-XL configurations through day 38](../figures/xl-training.svg)

The six-adapter run keeps the backbone frozen. Five experts receive domain text and a sixth distills dreams from the frozen base. Half the dream budget follows traffic and half is split evenly among the six teachers. The router observes the first 16 tokens and mixes the two selected experts’ next-token probabilities. The independent comparison uses this top-2 route.

## Per-checkpoint scores

### Full weights, no dreams, day 38

![GPT-2-XL CE by dataset for full weights, no dreams, day 38](../tables/xl-no-dreams-38.svg)

<details>
<summary>Show numerical values</summary>

| Dataset | Base CE | Trained CE | Δ CE | Δ % |
| --- | ---: | ---: | ---: | ---: |
| Python | 2.3826 | 1.5705 | −0.8121 | −34.0837% |
| German | 3.5797 | 3.1198 | −0.4600 | −12.8494% |
| Dutch | 4.0104 | 3.5667 | −0.4437 | −11.0629% |
| PubMed | 2.5787 | 2.5912 | +0.0124 | +0.4818% |
| French | 3.4908 | 3.2499 | −0.2409 | −6.9000% |
| Web | 3.2428 | 3.3006 | +0.0578 | +1.7810% |
| C4 | 3.2115 | 3.2387 | +0.0272 | +0.8473% |
| Pile | 2.9449 | 2.7835 | −0.1614 | −5.4813% |
| **Five trained domains** | 3.2085 | 2.8196 | −0.3888 | −12.1190% |
| **Three general sets** | 3.1331 | 3.1076 | −0.0255 | −0.8134% |
| **All eight sets** | 3.1802 | 2.9276 | −0.2526 | −7.9422% |

</details>

### Six routed LoRAs, day 38

The reported run resumed from the day-15 checkpoint and completed 14,744 updates. It reproduced the original seed-0 scores on all eight datasets for top-1, top-2 and top-3 routing. This checks reproducibility after resuming training. Variation across seeds remains untested.

![GPT-2-XL CE by dataset for six routed LoRAs, day 38](../tables/xl-six-38.svg)

<details>
<summary>Show numerical values</summary>

| Dataset | Base CE | Top-2 CE | Δ CE | Δ % | Top-3 | Top-1 | Known domain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python | 2.3826 | 1.8484 | −0.5341 | −22.4186% | 1.8464<br>−0.5362 (−22.5057%) | 1.8634<br>−0.5192 (−21.7928%) | 1.7431<br>−0.6395 (−26.8390%) |
| German | 3.5797 | 3.4390 | −0.1408 | −3.9331% | 3.4359<br>−0.1438 (−4.0170%) | 3.4493<br>−0.1305 (−3.6448%) | 3.3989<br>−0.1808 (−5.0511%) |
| Dutch | 4.0104 | 3.8210 | −0.1894 | −4.7231% | 3.8189<br>−0.1915 (−4.7758%) | 3.8291<br>−0.1813 (−4.5197%) | 3.7735<br>−0.2369 (−5.9062%) |
| PubMed | 2.5787 | 2.5880 | +0.0092 | +0.3569% | 2.5868<br>+0.0080 (+0.3111%) | 2.5926<br>+0.0138 (+0.5363%) | 2.5811<br>+0.0024 (+0.0911%) |
| French | 3.4908 | 3.4047 | −0.0861 | −2.4672% | 3.4031<br>−0.0877 (−2.5111%) | 3.4138<br>−0.0770 (−2.2059%) | 3.3937<br>−0.0971 (−2.7828%) |
| Web | 3.2428 | 3.2715 | +0.0287 | +0.8852% | 3.2667<br>+0.0239 (+0.7363%) | 3.2901<br>+0.0473 (+1.4592%) | — |
| C4 | 3.2115 | 3.2330 | +0.0215 | +0.6701% | 3.2268<br>+0.0153 (+0.4768%) | 3.2546<br>+0.0431 (+1.3409%) | — |
| Pile | 2.9449 | 2.8691 | −0.0758 | −2.5747% | 2.8640<br>−0.0809 (−2.7464%) | 2.8931<br>−0.0518 (−1.7586%) | — |
| **Five trained domains** | 3.2085 | 3.0202 | −0.1883 | −5.8675% | 3.0182<br>−0.1902 (−5.9292%) | 3.0296<br>−0.1788 (−5.5736%) | 2.9781<br>−0.2304 (−7.1806%) |
| **Three general sets** | 3.1331 | 3.1245 | −0.0085 | −0.2723% | 3.1192<br>−0.0139 (−0.4435%) | 3.1459<br>+0.0129 (+0.4106%) | — |
| **All eight sets** | 3.1802 | 3.0593 | −0.1209 | −3.8004% | 3.0561<br>−0.1241 (−3.9026%) | 3.0732<br>−0.1069 (−3.3628%) | — |

</details>
