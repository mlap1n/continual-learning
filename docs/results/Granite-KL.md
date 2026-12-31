# Granite 3.1 1B | KL-prioritized dreams

[Run the experiment](../../experiments/granite/README.md) · [Project results](../../README.md#results) · [Current data protocol](../../experiments/granite/README.md#data)

> **Historical measurements.** These runs used first revisions of Wikipedia articles. The public workflow now samples a fixed November 2023 dump and recalibrates the expert mask. Its scores must be reported separately.

Across six paired runs, mean first-language KL on day 3 was **0.01900** with uniform replay and **0.01702** with KL-prioritized replay (−10.4%). First-language cross-entropy (CE) was 0.00035 nats per token higher with KL prioritization. The decrease in second-language CE was 1.3% smaller. All six pairs showed the same direction of change for each metric.

## Experiment

We trained 12 native feed-forward experts in Granite 3.1 1B A400M Base. Day 1 used Dutch Wikipedia and days 2 and 3 used German Wikipedia, or vice versa. We ran each language order with seeds 0, 1 and 2.

Both methods started from the same day 1 weights and Adam state within each pair. They used the same text batches and update counts. The day 2 dream pool was identical within each pair. Each method generated its day 3 pool from its own day 2 checkpoint.

- **Uniform (B)** sampled 16 dreams uniformly per batch.
- **KL priority (K)** sampled four uniformly and 12 in proportion to each dream's mean forward KL from the daily teacher to the student. The sampler refreshed scores five times per day using the teacher's top 32 tokens and a single bin for the remaining probability mass.

## Day 3 results

![Day 3 uniform and KL-prioritized replay scores and paired differences by language order and seed](../figures/granite-kl.svg)

<details>
<summary>Show numerical values and training time</summary>

| Language order | Replay | First ΔCE | First KL | Second gain | Minutes |
| --- | --- | ---: | ---: | ---: | ---: |
| Dutch → German | Uniform | −0.01398 | 0.01860 | 0.06722 | 40.2 |
| Dutch → German | KL priority | −0.01361 | 0.01674 | 0.06659 | 52.7 |
| German → Dutch | Uniform | −0.01545 | 0.01941 | 0.08035 | 39.6 |
| German → Dutch | KL priority | −0.01513 | 0.01730 | 0.07901 | 52.6 |
| Both orders | Uniform | −0.01472 | 0.01900 | 0.07379 | 39.9 |
| Both orders | KL priority | −0.01437 | 0.01702 | 0.07280 | 52.7 |

</details>

Each order averages three seeds. Overall means give equal weight to all six pairs. Percentage changes use unrounded means with uniform replay as the reference.

Mean time per run for days 2 and 3 combined was **39.9 minutes** with uniform replay and **52.7 minutes** with KL priority (+32.0%). Times include training, dream generation and priority scoring on one GTX 1080 Ti. They exclude benchmark evaluation and checkpoint writes.

## Measurements

We scored 512 held-out windows per set, with 256 next-token predictions per window. The table reports Dutch and German Wikipedia results. We also evaluated English WikiText-103 and C4. All three metrics use nats per token.

- **First ΔCE** is day 3 CE minus day 1 CE on the first language.
- **First KL** is forward KL from the day 1 model to the day 3 model over the full vocabulary on identical first-language prefixes.
- **Second gain** is day 1 CE minus day 3 CE on the second language.
