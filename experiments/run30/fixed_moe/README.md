# Fixed-domain LoRA finetune_free

The five-domain experiment shares a frozen GPT-2-Medium backbone and LM head. Five rank-4 adapters specialize on Python,
German Wikipedia, Dutch Wikipedia, PubMed abstracts and French Wikipedia.
The parameter-matched control has one rank-20 adapter. Each arm has 1,025,620
trainable parameters. Learning rate comes from the historical LoRA profile.

Text windows and mixed-day ownership follow the experiment schedule.
The 32 daily reference windows are excluded before training and centroid
updates. Full runs have 114 global text steps, 274 global top-32 steps and
2,048 freely generated windows per day. Text batches share their order across
arms. The LoRA experiment uses independent deterministic random streams for
text ordering and dream sampling. It records metrics for comparison with full-weight training.

In the fixed arm, domain labels select the student adapter for text training.
The automatic evaluator chooses the nearest seen centroid from the first
16 hidden states. It compares automatic routing and routing with known labels
on identical adapters and reports a hindsight best-adapter reference on the
suffix. Centroids use prior/current training windows only. Reported full CE
includes all positions. The suffix metric for routing excludes visible targets.

Before text updates, a frozen copy of each active adapter generates its own
free pool and supplies the top-32 targets. The ID of this teacher also selects
the student adapter for dreams. Dream quotas follow actual domain shares
after the daily holdout. Use two cards for one learner and one generator, or
four cards for one learner and three generators. Each card holds a frozen
backbone copy. With three generators, contiguous 32-window chunks use disjoint
Philox offsets and are assembled in historical order. The CUDA startup check
compares tokens and top-32 targets with the serial sampler. Launch is
sequential and guarded against 85% host CPU, RAM, aggregate GPU
utilisation/power and peak card VRAM.

## Launch

From the repository root, use a unique output directory. Set the input paths in the [root README](../../../README.md).

```sh
python3 -B -u experiments/run30/fixed_moe/launch.py runs/run30-fixed-moe-smoke --smoke --hours 0.5 --stop-after 1
python3 -B -u experiments/run30/fixed_moe/launch.py runs/run30-fixed-moe-smoke --smoke --resume
python3 -B experiments/run30/fixed_moe/compare.py runs/run30-fixed-moe-smoke
```

The smoke program uses three selected days (15, 27 and 28) with smaller
budgets and evaluation subsets. It exercises all five adapters and both
mixed-day types. Smoke output is an integration check.

A full paired launch uses the complete 38-day schedule. The launcher accepts
a single arm with --arm single or --arm fixed and accepts a shared paired
execution deadline of up to 12 hours. Resume reuses the recorded deadline.
The paired reporter accepts two arms in the same output directory.

```sh
python3 -B -u experiments/run30/fixed_moe/launch.py runs/run30-fixed-moe-seed0 --seed 0 --hours 12
python3 -B experiments/run30/fixed_moe/compare.py runs/run30-fixed-moe-seed0
```

Each arm saves an atomic last.pt with adapter weights, Adam state, centroids,
the day cursor and evaluation records. The next launch restores from it.
Per-day records and launch telemetry remain in the run directory. The paired report validates matching source windows
and budgets, then measures held-out suffix adaptation and forgetting before
returning domains. Gains are pilot estimates for the selected seed and cache.

## Resume on four cards

After the previous container exits, resume a two-card run with its original
arm, seed and smoke options, followed by --gpu 0 1 2 3 --resume --migrate-gpus.
The launcher preserves the original deadline and records the device change.
The trainer recognizes checkpoints from the pinned two-card revision.
Subsequent resumes use --gpu 0 1 2 3 --resume.

## Probe the router on saved day-38 adapters

```sh
python3 -B -u experiments/run30/fixed_moe/launch_router_probe.py \
  runs/run30-fixed-moe-seed0 runs/run30-fixed-moe-router-probe-new
```

The probe keeps the adapters from both completed arms frozen. It fits nearest
centroids and class-balanced linear classifiers on the 16-, 32-, and 64-token
prefix embeddings of windows seen in training. Exact 32-token overlaps with
the fixed validation data are excluded from router fitting. The report
includes the original saved centroid, the known-domain choice, the single
adapter, and all six new configurations. Each uses the same suffix starting
at token 65. The output includes a check on the historical route counts and
a secondary evaluation on windows without those exact overlaps. The offline Docker job uses one GPU and the shared load guard.

### Compare NLL-based routers

```sh
python3 -B -u experiments/run30/fixed_moe/launch_router_probe.py \
  runs/run30-fixed-moe-seed0 runs/run30-fixed-moe-router-probe-cost-new \
  --previous runs/run30-fixed-moe-router-probe-new
```

This reuses the saved linear classifier on 16 tokens, then compares it with
prefix NLL, predicted suffix NLL, and a top-two probability mixture. The
learner and all five adapters from day 38 are frozen. A separate router
calibration split selects the regression penalty and mixture temperature.
All four routes use the first 16 tokens and are scored from token 65.

The probe evaluates the eight archival sets and the independent holdout windows when `CL_BENCHMARK` is set. Without that variable the historical
probe uses the filtered daily reference split.
The result includes the rank-20 adapter, known-domain route, and hindsight
best single expert for comparison. Output includes comparison.json and
cost-router.pt.

### Compare full-window NLL

```sh
python3 -B -u experiments/run30/fixed_moe/launch_router_probe.py \
  runs/run30-fixed-moe-seed0 runs/run30-fixed-moe-router-probe-full-window-new \
  --previous runs/run30-fixed-moe-router-probe-new \
  --full-window-from runs/run30-fixed-moe-router-probe-cost-new
```

The probe reuses both fitted routers and scores all 256 next-token targets
in each of the 128 windows per archival set. It reproduces the previous
route counts and reads the standalone historical `finetune_free` CE from
the recorded CE values for seed 0, day 38. The report's `archive` view
applies the selected route to the whole window after observing the prefix.
The `archive_causal` view uses frozen GPT-2 for the first 15 predictions and
activates the selected route at token 17. Both use the same full-window
controls and report top-two and top-three probability mixtures from the
same saved cost predictor and temperature. The `fresh_causal` panel applies
the same causal evaluation to the independent holdout set.

### Five rank-16 adapters with traffic-weighted dreams

```sh
python3 -B -u experiments/run30/fixed_moe/launch.py \
  runs/run30-fixed-moe-adaptive-r16-new --arm adaptive --gpu 0 1 2 3
```

The adaptive arm uses the same text stream, 114 text updates, 274
dream updates and a total of 2,048 dreams per day. Real text updates its
known-domain adapter. A supervised centroid head uses the domain label
and the first 16 tokens, and its prediction is scored before observing
the current day's labels. The cost router fits per-expert suffix NLL
regret on a rolling set of up to 32 real training windows per domain
and refreshes the targets against the current adapters at each day's end.
It uses the frozen backbone's 16-token features.

The cost router mixes expert token probabilities with a softmax over
negative predicted NLL at temperature 0.03. Daily evaluation scores
top-1, top-2, top-3 and known-domain routes. For a live mixture of two or
three experts, `adaptive_eval.routed_generate` takes the loaded model,
head, router and prefix, then samples using the same weighted
probabilities. The automatic routes begin at token 17.

Day 1 starts with uniform dream shares. The previous day's smoothed
shares determine each quota. Roughly 20% of slots go to an equal floor,
with at least one full generation batch per expert, and the rest are
assigned proportionally. Every expert distills its own pre-update
snapshot. The traffic estimator counts each real training window once
and applies an EMA with 0.25 weight on the latest day. Use
`--traffic-top-k 3` to count top-three mixtures for budgeting. The default
uses top-two mixtures. Both variants are evaluated every day.

For the uniform control, use a separate run directory and pass
`--uniform-dreams`. Each expert receives an equal share to within one
window and one update. The router still trains and records traffic.
Use the same flag when resuming this control.

Use `--half-uniform-dreams` for the 50/50 comparison. The learner
splits 1,024 dreams and 137 distillation steps equally and assigns the
other 1,024 dreams and 137 steps by smoothed traffic. The same
flag is required on resume. This uses the same router and total budget.

Pass both `--half-uniform-dreams` and `--base-dreams` to run a clean
76-day experiment from the base. The second cycle repeats the first
cycle's real windows, fit splits and batches. Dream RNGs follow the
absolute day. The frozen base receives 171 dreams and 23 steps out of the
equal half. The base generates its own top-32 targets and the five LoRAs
distill disjoint, equally sized parts of that pool. The other half stays
proportional to the five-adapter router traffic. The base is a teacher
only. A single daily checkpoint rolls forward, with the day-38
checkpoint pinned separately before proceeding to day 76. The launcher
uses three CPU slots in this mode and retains the 85% node and 12-hour
limits. Use both flags on resume.

Add `--base-lora` to send all 171 frozen-base dreams and their 23
distillation steps to a sixth rank-16 adapter. The five domain adapters
keep their real text labels and their own dream teachers. Automatic
probability mixtures can select any of the six adapters. The traffic
half of the training budget stays with the five domain adapters, so the
frozen-base teacher's quota remains fixed. Repeat the flag on resume.

The learner uses the first GPU and the remaining GPUs generate dreams.
To check the sampler and checkpoint recovery with reduced data and dream
budgets, add `--smoke --hours .5 --stop-after 1` for the first invocation.
Resume in the same directory with `--resume`, the original arm, GPUs,
traffic mode and `--smoke`. The original run deadline is shared across
invocations. The rolling checkpoint contains the adapters, optimizer,
domain head, cost fit, traffic shares, router replay and daily records.

### Frozen r16 comparison on fresh, perturbed routing prefixes

```sh
python3 -B -u experiments/run30/fixed_moe/launch_noise_probe.py \
  "runs/run30-fixed-moe-adaptive-r16-new" \
  "runs/run30-fixed-moe-adaptive-r16-uniform" \
  /path/to/probe-inputs runs/run30-fixed-moe-noise-probe-new
```

For the fallback evaluation, the external input directory contains WikiText-103 validation
parquet, the second English C4 validation shard, and the Pile-10k parquet,
stored as `web.parquet`, `c4.json.gz`, and `pile.parquet`. A `sources.json`
object maps `web`, `c4`, and `pile` to each file's name, source URL and byte
size. Pass `--half-uniform runs/run30-fixed-moe-adaptive-r16-half-uniform`
to include the completed 50/50 checkpoint. The worker starts WikiText
and Pile after their first 512 rows.
With `CL_BENCHMARK` set, the worker uses all 4,203 pinned fresh windows. The historical fallback uses unused in-domain daily reference windows and
removes exact 32-token intersections with real training windows and the
archival validation, and deduplicates selected windows.

For each window, the clean router input has the first 16 tokens. Three
paired conditions replace the first eight of those tokens with a greeting,
a stock reply or unrelated text. Both checkpoints score their top-two and
top-three probability mixtures on the same clean context and on targets
starting at token 17. The shared frozen GPT-2 baseline has no routing
step. The output `comparison.json` includes the mean NLL, paired NLL
change, route changes, and data selection. The test
runs without weight or router updates.

### Measure the dedicated base adapter on saved checkpoints

```sh
python3 -B -u experiments/run30/fixed_moe/launch_base_adapter_probe.py \
  "runs/run30-fixed-moe-adaptive-r16-base-lora" \
  /path/to/probe-inputs runs/run30-fixed-moe-base-adapter-probe-new
```

This offline probe accepts a completed or deadline-stopped run that has
a pinned day-38 and later checkpoint. It scores the clean fresh windows
from the independent holdout set with all adapters frozen. For each checkpoint
it reports top-two and top-three routing with the sixth adapter allowed
and with ranking restricted to the five domain adapters. Both
conditions use the same predicted costs and continuation. It also
scores the sixth adapter alone against frozen GPT-2 and records its
routing weight, inclusion rate and first-choice rate.
