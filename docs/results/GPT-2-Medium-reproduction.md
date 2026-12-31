# GPT-2-Medium | Day-one reproducibility

Both full-weight runs reproduced every recorded day-one cross-entropy (CE) value and the teacher KL at its reported precision. The separate drift diagnostic changed slightly on regenerated prompts.

## Protocol

Build the image with `docker build --pull --no-cache -f docker/Dockerfile -t "$CL_IMAGE" docker` in the [Quick Start](../../README.md#quick-start). Start with an empty data directory. After preparing the inputs, run the two commands sequentially.

~~~bash
python3 -m swift_training.run30 train medium-nodream --target-day 1 --out runs/check-nodream
python3 -m swift_training.run30 train medium-free --target-day 1 --out runs/check-free
~~~

The check used four GTX 1080 Ti GPUs, FP32 Adam, seed 0, learning rate 0.00003 and a global batch of 16. Day 1 had 640 Python windows, with 32 held aside and 608 seen three times. Both arms took 114 text steps. Dream replay added 114 interleaved steps and 160 consolidation steps on 2,048 generated sequences.

## Comparison with the first day of the previous 38-day runs

Each column reports mean CE in nats per target token on the daily validation sets (128 windows per set). The original and rebuilt runs gave identical values in all cells before rounding. The eight-set mean gives each set equal weight.

| Set | Initial | No dreams | Dreams |
| --- | ---: | ---: | ---: |
| Python | 2.697469 | 1.813549 | 1.827616 |
| German | 3.648767 | 3.694760 | 3.613308 |
| Dutch | 4.653900 | 4.764515 | 4.635017 |
| PubMed | 2.978840 | 3.089840 | 2.983132 |
| French | 3.769677 | 3.825945 | 3.735233 |
| Web | 3.362334 | 3.503643 | 3.343184 |
| C4 | 3.385241 | 3.509991 | 3.384370 |
| Pile | 3.217338 | 3.242937 | 3.124664 |
| **Mean** | **3.464196** | **3.430648** | **3.330816** |

| Metric | No dreams, original | No dreams, rebuilt | Dreams, original | Dreams, rebuilt |
| --- | ---: | ---: | ---: | ---: |
| Teacher KL | 0.218572 | 0.218572 | 0.010459 | 0.010459 |
| Base-model KL on diagnostic samples | 0.20508 | 0.20627 | 0.01236 | 0.01314 |
| Day wall time (s) | 307.27 | 372.40 | 898.80 | 981.46 |

Teacher KL measures the change in next-token probabilities on held-out sequences from the pre-update teacher. Base-model KL uses the first 64 of 512 independently regenerated sequences. Prompt differences limit comparison of that metric. Day wall time includes generation and validation. Including startup, calibration, saving and restart checks, the two verification jobs took 668 and 1,330 seconds respectively.

## Verification scope

- Two independent builds from the downloaded source documents produced byte-identical settings, training and validation tensors, and diagnostic samples. During diagnostic generation the CUDA allocator reported memory pressure on the 11 GB card and recovered automatically in both builds.
- Ordered training windows matched all 38 daily digests. The independent 4,203-window benchmark matched its published file digest. Day-one comparisons use daily validation because that is what the original daily records contain.
- Each worker saved day 1 and exited. A new container loaded the checkpoint and verified all weights and Adam tensors on three replicas, both memory stores and CPU and CUDA random states. Re-evaluation gave zero absolute CE difference on all eight sets in both arms.
- These checks cover one day on one hardware configuration. They do not establish equality of the historical weights, a day-two update or a complete 38-day run.
