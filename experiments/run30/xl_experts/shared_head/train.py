"""Fixed-domain LoRA finetune_free on the frozen GPT-2 XL head."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import monotonic, time

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM

import replay_runtime as run30
from adaptive_eval import evaluate_adaptive, fit_cost_router, routed_generate
from adaptive_router import AdaptiveRouter, RANK
from base_dreams import base_teacher_quota, distillation_targets, split_base_pool
from evaluate import evaluate
from parallel_dreams import CHUNK, generate_parallel, verify_sampler
from shared_lora import SHARED, base_dream_logp, domain_logits, domain_snapshot
from fixed_core import Centroids, DOMAINS, LoRAHead, PREFIX, allocate, owners_for, text_plan

REFERENCE = Path("/reference/run30_gpt2medium")
MODEL = Path("/model")
OUT = Path("/output")
AUDIT = Path("/audit")
PRE_BASE_LORA_CODE = {
    "train.py": "178dfcb71408ac530183e47afe0cdf74ffe99661522318c99a7687be609181ec",
    "adaptive_router.py": "1b95bf903b928c8529ff745d0a440707f3f0ec04a7913d88b9c3a61e778bb8d3",
    "adaptive_eval.py": "857b2f2d061d0e4a36cb5c84ebf86d26b6544e67f93f10a550498c45d3bef63c",
    "base_dreams.py": "287eabb49194b6abf0cccfd4e9ddac41153175a9e2120356c1c08c0236d1e1d5",
}
PRE_BASE_DREAMS_TRAIN_SHA = "b721ad46a06683db79e103e4b4ea49dd96addad26015594590fcdaa89b021298"
PRE_HALF_TRAIN_SHA = "1b685c60f3b75f54df381a8d79bc530122b3a78d78c304de1ef405492f05a7e3"
PRE_HALF_ROUTER_SHA = "453f53c4be6a479c689f310034a777b2e7f7a6b8c8f3ca686de34d27313189c4"
PRE_UNIFORM_TRAIN_SHA = "bb4e199650ad43810c728083284757baa2d274fdd5bed92c0fb90e5a1b566918"
PRE_UNIFORM_ROUTER_SHA = "58dee2b9c308c0be2713dc300509aaa3d06eeb714ecb3d24add09b757bd92dac"
PRE_ADAPTIVE_TRAIN_SHA = "e6c749cefc1bfa0b577f63e48d659a83b0d5002d5b8ebf8a81a87bc757d17dee"
LEGACY_TRAIN_SHA = "d9dff4eb837f064a64da3d2b8c97c9cb73825ee04400e011fade99130023af0d"
SHA = {
    "settings30.json": "0a725e7d9c7782ee59ceba4daa1f88ac079195912f88518b1cc3203e77fc9bec",
    "data30_gpt2-medium_T256.pt": "20e903bceabe9c281cb155253b91712bda9495c9cb872b78fd1f41998b59a4c2",
    "model.safetensors": "0f8b28eb05a8075f48b61b6f35332978c74fc7763fa9fb4051a1c30511736a6a",
    "replay_runtime.py": "573881dca773140697b51319f3e6605f8df2bc63736a1eaf631c803bc7b6c9ec",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, values):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def frozen_model(device):
    return AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, use_safetensors=True,
        dtype=torch.float32, device_map={"": device}, attn_implementation="sdpa",
    ).eval().requires_grad_(False)


class Teacher:
    def __init__(self, backbone, snapshot):
        self.model = backbone
        self.adapter = snapshot.to(backbone.device) if snapshot is not None else None

    @torch.no_grad()
    def logits(self, ids, past=None, cache=False, last=False):
        result = self.model.transformer(input_ids=ids, past_key_values=past, use_cache=cache or past is not None)
        hidden = result.last_hidden_state[:, -1:] if last else result.last_hidden_state
        logits = self.model.lm_head(hidden)
        if self.adapter is not None:
            logits = logits + self.adapter(hidden)
        return logits, result.past_key_values


@torch.no_grad()
def encode(model, rows):
    return torch.cat([
        model.transformer(part[:, :-1].to(model.device, dtype=torch.long), use_cache=False).last_hidden_state.cpu()
        for part in rows.split(8)
    ])


def token_loss(logits, targets):
    return F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")


class Experiment:
    def __init__(self, arm, cfg, data, seed, smoke, output, traffic_top_k=2,
                 *, uniform_dreams=False, half_uniform_dreams=False, base_dreams=False,
                 base_lora=False):
        self.output = output
        self.output.mkdir(exist_ok=True, parents=True)
        self.model = frozen_model("cuda:0")
        self.generators = [frozen_model(f"cuda:{i}") for i in range(1, torch.cuda.device_count())]
        self.adaptive = arm == "adaptive"
        self.uniform_dreams = uniform_dreams
        self.half_uniform_dreams = half_uniform_dreams
        self.base_dreams = base_dreams
        self.base_lora = base_lora
        self.fixed = arm != "single"
        self.cfg, self.data, self.seed = cfg, data, seed
        ranks = [RANK if self.adaptive else 4] * len(DOMAINS) if self.fixed else [20]
        if self.base_lora:
            ranks.append(RANK)
        self.head = LoRAHead(self.model.lm_head, ranks)
        if self.adaptive:
            self.router = AdaptiveRouter(len(DOMAINS), self.model.config.n_embd, cfg["T"] + 1,
                                         traffic_top_k, admit_base=False)
        else:
            self.router = Centroids(len(DOMAINS), self.model.config.n_embd)
        assert self.model.config.n_layer == 48 and self.model.config.n_embd == 1600
        assert self.head.trainable_count == sum(ranks) * (1600 + 50257)
        self.opt = torch.optim.Adam(self.head.adapters.parameters(), lr=cfg["lora_lr"], foreach=False)
        self.val_n = 4 if smoke else 128
        self.drift_n = 4 if smoke else cfg["n_drift"]
        self.identity = dict(arm=arm, seed=seed, smoke=smoke, inputs=SHA, code={
            file: digest(Path(__file__).with_name(file)) for file in ("train.py", "fixed_core.py", "evaluate.py", "parallel_dreams.py", "shared_lora.py")
        })
        if self.adaptive:
            self.identity["traffic_top_k"] = traffic_top_k
            if self.uniform_dreams:
                self.identity["uniform_dreams"] = True
            if self.half_uniform_dreams:
                self.identity["half_uniform_dreams"] = True
            for name in ("adaptive_router.py", "adaptive_eval.py"):
                self.identity["code"][name] = digest(Path(__file__).with_name(name))
        if self.base_dreams:
            self.identity["base_dreams"] = True
            if self.base_lora:
                self.identity["base_lora"] = True
            self.identity["code"]["base_dreams.py"] = digest(Path(__file__).with_name("base_dreams.py"))

    @torch.no_grad()
    def dreams(self, counts, day):
        seed = 2_000_029*(self.seed+1)+104_729*day
        domain_count = len(self.head.adapters) - int(self.base_lora)
        snapshots = {owner: domain_snapshot(self.head, owner).cpu()
                     for owner in range(domain_count) if counts[owner]}
        if self.base_dreams:
            snapshots[domain_count] = None
        start = monotonic()
        results = generate_parallel(self.generators, Teacher, snapshots, counts, seed, self.cfg)
        source_s = monotonic()-start
        by_owner = {owner: [] for owner in snapshots}
        for _, owner, tokens, probs, ids in results:
            by_owner[owner].append((tokens, probs, ids))
        pools = {}
        for owner, chunks in by_owner.items():
            tokens, probs, ids = (torch.cat(parts) for parts in zip(*chunks))
            if len(tokens) != counts[owner]:
                raise RuntimeError(f"Wrong number of dream windows for adapter {owner}")
            pools[owner] = (encode(self.model, tokens), probs, ids)
        return pools, source_s

    def update(self, hidden, owners, targets, top_ids=None):
        self.opt.zero_grad(set_to_none=True)
        device = self.model.device
        total_tokens = hidden.shape[0]*hidden.shape[1]
        for owner in owners.unique().tolist():
            indices = (owners == owner).nonzero().flatten()
            for chunk in indices.split(2 if owner == SHARED else 4):
                states = hidden[chunk].to(device)
                if top_ids is None:
                    assert owner != SHARED
                    logits = domain_logits(self.head, states, owner)
                    loss = token_loss(logits, targets[chunk].to(device, dtype=torch.long)).sum()
                else:
                    log_p = (base_dream_logp(self.head, self.router, states) if owner == SHARED
                             else domain_logits(self.head, states, owner).log_softmax(-1))
                    soft = run30.dream_target(log_p,
                        (targets[chunk].to(device), top_ids[chunk].to(device, dtype=torch.long)))
                    loss = -(soft*log_p).sum()
                (loss/total_tokens).backward()
        torch.nn.utils.clip_grad_norm_(self.head.adapters.parameters(), self.cfg["clip"], error_if_nonfinite=True)
        self.opt.step()

    def mark(self, stage, **fields):
        dump(OUT/"progress.json", dict(stage=stage, epoch=time(), **fields))

    def day(self, index):
        start = monotonic()
        cfg = self.cfg
        cycle_day = (index - 1) % (len(cfg["schedule_of"]) - 1) + 1
        rows = run30.night_windows(self.data, cfg, cycle_day)
        true_owners = owners_for(cfg["schedule_of"][cycle_day], len(rows))
        owners = true_owners if self.fixed else torch.zeros_like(true_owners)
        train, batches = text_plan(len(rows), cfg["ref"], cfg["batch"], cfg["passes"], self.seed, cycle_day)
        counts = torch.bincount(owners[train], minlength=len(self.head.adapters)).tolist()
        targets = rows[:, 1:]
        self.mark('encoding_real', day=index, rows=len(rows))
        text_states = encode(self.model, rows)
        n_dream = len(batches) + cfg["rem"]
        routing = {}
        if self.adaptive:
            quota_mode = dict(uniform=self.uniform_dreams, half_uniform=self.half_uniform_dreams)
            prior = self.router.traffic.tolist()
            if self.base_dreams:
                n_pool = base_teacher_quota(cfg["pool"], cfg["batch"], prior)
                n_rehearse = base_teacher_quota(n_dream, 1, prior)
                print(f"adaptive day={index} 50/50+base dreams={n_pool} dream_steps={n_rehearse}", flush=True)
            else:
                n_pool = self.router.quota(cfg["pool"], cfg["batch"], **quota_mode)
                n_rehearse = self.router.quota(n_dream, 1, **quota_mode)
                if any(quota_mode.values()):
                    mode = "50/50" if self.half_uniform_dreams else "uniform"
                    print(f"adaptive day={index} {mode} dreams={n_pool} dream_steps={n_rehearse}", flush=True)
            correct, share = self.router.observe_real(
                rows[train], text_states[train, :PREFIX].mean(1), true_owners[train])
            routing = dict(prior_dream_shares=prior, real_traffic_shares=share.tolist(),
                           next_dream_shares=self.router.traffic.tolist(), domain_correct_before=correct,
                           real_windows=len(train))
            if any(quota_mode.values()):
                routing["prior_traffic_shares"] = routing.pop("prior_dream_shares")
                routing["next_traffic_shares"] = routing.pop("next_dream_shares")
        else:
            if self.fixed:
                self.router.observe(text_states[train, :PREFIX].mean(1), true_owners[train])
            n_pool = allocate(cfg["pool"], counts)
            n_rehearse = allocate(n_dream, counts)
        if any(0 < size < cfg["batch"] for size in n_pool):
            raise ValueError(f"Dream pool too small for a full owner batch: {n_pool}")
        self.mark("generation", day=index, dreams=sum(n_pool), generators=len(self.generators))
        gen_start = monotonic()
        pools, teacher_s = self.dreams(n_pool, index)
        gen_time = monotonic()-gen_start
        dream_rng = torch.Generator().manual_seed(3_000_017*(self.seed+1)+104_729*index)
        teachers = torch.repeat_interleave(torch.arange(len(n_rehearse)), torch.tensor(n_rehearse))
        order = torch.randperm(len(teachers), generator=dream_rng)
        learners = teachers
        if self.base_dreams:
            base = len(DOMAINS)
            learners = distillation_targets(teachers, base, dedicated_base=self.base_lora)
            if self.base_lora:
                base_windows_by_adapter = [0] * base + [n_pool[base]]
            else:
                base_pools = split_base_pool(pools.pop(base), base)
                base_windows_by_adapter = [len(part[0]) for part in base_pools]
            routing.update(cycle_day=cycle_day,
                           base_dream_windows=n_pool.pop(), base_dream_steps=n_rehearse.pop(),
                           base_dream_windows_by_adapter=base_windows_by_adapter,
                           base_dream_steps_by_adapter=(learners[teachers == base]
                                                        .bincount(minlength=len(self.head.adapters)).tolist()))
        text_s = dream_s = 0.0
        for j, (teacher, owner) in enumerate(zip(teachers[order].tolist(), learners[order].tolist())):
            if j < len(batches):
                batch = batches[j]
                then = monotonic()
                self.update(text_states[batch], owners[batch], targets[batch])
                text_s += monotonic()-then
            then = monotonic()
            states, probs, ids = pools[teacher] if teacher == owner else base_pools[owner]
            batch = torch.randperm(len(states), generator=dream_rng)[:cfg["batch"]]
            self.update(states[batch], torch.full((len(batch),), owner), probs[batch], ids[batch])
            dream_s += monotonic()-then
            if j % 32 == 0:
                self.mark("training", day=index, dream_steps=j+1, dream_total=n_dream, text_steps=min(j+1,len(batches)))
                print(f"{self.identity['arm']} day={index} dream_steps={j+1}/{n_dream}", flush=True)
        del pools, text_states
        if self.base_dreams and not self.base_lora:
            del base_pools
        if self.adaptive:
            then = monotonic()
            fit_cost_router(self)
            routing["cost_fit_s"] = monotonic()-then
        self.mark("archive_evaluation", day=index)
        return dict(day=index, text_steps=len(batches), dream_steps=n_dream, text_by_adapter=counts,
                    dream_windows_by_adapter=n_pool, dream_steps_by_adapter=n_rehearse,
                    inputs_sha256=hashlib.sha256(rows.contiguous().numpy().tobytes()).hexdigest(),
                    fit_sha256=hashlib.sha256(train.numpy().tobytes()).hexdigest(),
                    routed_domains=dict(zip(DOMAINS, torch.bincount(true_owners[train], minlength=len(DOMAINS)).tolist())),
                    dream_generation_and_targets_s=gen_time, teacher_gpu_s=teacher_s,
                    generator_gpu_count=len(self.generators), text_s=text_s, dream_training_s=dream_s,
                    **routing, **self.evaluate(), wall_s=monotonic()-start)

    def evaluate(self):
        if not self.adaptive:
            return evaluate(self, encode, token_loss)
        metrics = evaluate_adaptive(self)
        if self.identity["smoke"]:
            prefix = self.data["val"]["code"][0, :PREFIX]
            generator = torch.Generator(device=self.model.device).manual_seed(self.seed)
            metrics["smoke_generated_tokens"] = {
                str(k): routed_generate(self.model, self.head, self.router, prefix, 2,
                                        k=k, generator=generator)[PREFIX:].tolist()
                for k in (2, 3)
            }
        return metrics

    def preserve_day38(self, checkpoint, day):
        if self.base_dreams and day == 38:
            snapshot = self.output / "day38.pt"
            if not snapshot.is_file():
                os.link(checkpoint, snapshot)
            dump(self.output / "day38.json", dict(day=day, checkpoint_sha256=digest(snapshot)))

    def fresh_evaluation(self):
        path = AUDIT/"windows.pt"
        meta = json.loads((AUDIT/"selection.json").read_bytes())
        assert digest(path) == meta["windows_file_sha256"]
        fresh = torch.load(path, weights_only=True, mmap=True, map_location="cpu")["fresh"]
        windows = {name: item["rows"] for name,item in fresh.items()}
        assert len(windows) == 8 and sum(len(rows) for rows in windows.values()) == 4203
        return evaluate_adaptive(self, windows)

    def run(self, days, stop_after):
        checkpoint = self.output/"last.pt"
        proof = OUT/"dream-parity.json"
        if len(self.generators) == 3 and not proof.is_file():
            verify_sampler(run30, self.generators, Teacher, domain_snapshot(self.head, 0).cpu(), self.cfg)
            dump(proof, dict(generator_gpus=3, tokens=67, token_ids_match=True, top32_targets_match=True))
            print("Three-GPU sampler parity verified against serial Run 30", flush=True)
        if checkpoint.is_file():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            compatible = [self.identity]
            old_code = {name: PRE_BASE_LORA_CODE.get(name, sha) for name, sha in self.identity["code"].items()}
            if not self.base_lora:
                compatible.append(dict(self.identity, code=old_code))
            if not self.base_dreams:
                previous_code = {**old_code, "train.py": PRE_BASE_DREAMS_TRAIN_SHA}
                compatible.append(dict(self.identity, code=previous_code))
            if not self.half_uniform_dreams:
                previous_code = {**old_code, "train.py": PRE_HALF_TRAIN_SHA}
                if self.adaptive:
                    previous_code["adaptive_router.py"] = PRE_HALF_ROUTER_SHA
                compatible.append(dict(self.identity, code=previous_code))
            if not (self.uniform_dreams or self.half_uniform_dreams):
                previous_code = {**old_code, "train.py": PRE_UNIFORM_TRAIN_SHA}
                if self.adaptive:
                    previous_code["adaptive_router.py"] = PRE_UNIFORM_ROUTER_SHA
                compatible.append(dict(self.identity, code=previous_code))
            if not self.adaptive:
                previous = dict(self.identity, code={**old_code, "train.py": PRE_ADAPTIVE_TRAIN_SHA})
                legacy = dict(previous, code=dict(previous["code"]))
                del legacy["code"]["parallel_dreams.py"]
                legacy["code"]["train.py"] = LEGACY_TRAIN_SHA
                compatible.extend((previous, legacy))
            if saved["identity"] not in compatible:
                raise ValueError("Incompatible checkpoint protocol")
            if saved["identity"] != self.identity:
                print(f"{self.identity['arm']} verified legacy checkpoint SHA-256 {digest(checkpoint)}", flush=True)
            self.head.adapters.load_state_dict(saved["adapters"])
            self.router.load_state_dict(saved["router"])
            self.opt.load_state_dict(saved["optimizer"])
            records = saved["records"]
            if [r["day"] for r in records] != [0, *days][:len(records)]:
                raise ValueError("Invalid completed days in checkpoint")
            print(f"{self.identity['arm']} restored day {records[-1]['day']}", flush=True)
            dump(self.output/"records.json", records)
        else:
            self.mark("archive_evaluation", day=0)
            records = [dict(day=0, **self.evaluate())]
            dump(self.output/"records.json", records)
        self.preserve_day38(checkpoint, records[-1]["day"])
        pending = days[len(records)-1:][:stop_after]
        for day in pending:
            records.append(self.day(day))
            self.mark("checkpoint", day=day)
            temporary = self.output/"last.pending"
            with temporary.open("wb") as stream:
                torch.save(dict(identity=self.identity, adapters=self.head.adapters.state_dict(),
                    router=self.router.state_dict(), optimizer=self.opt.state_dict(), records=records), stream)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(checkpoint)
            fd = os.open(self.output, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            self.preserve_day38(checkpoint, day)
            dump(self.output/"records.json", records)
            self.mark("committed", day=day)
            print(f"{self.identity['arm']} committed day {day}", flush=True)
        if records[-1]["day"] == days[-1]:
            checkpoint_sha = digest(checkpoint)
            if days[-1] == 38 and self.base_lora and not self.identity["smoke"]:
                fresh = self.output/"fresh-evaluation.json"
                if not fresh.is_file():
                    self.mark("fresh_evaluation", day=38)
                    dump(fresh, dict(day=38, checkpoint_sha256=checkpoint_sha,
                                     **self.fresh_evaluation()))
                manifest = json.loads(fresh.read_bytes())
                assert manifest["day"] == 38 and manifest["checkpoint_sha256"] == checkpoint_sha
            dump(self.output/"complete.json", dict(day=days[-1], checkpoint_sha256=checkpoint_sha,
                                                 params=self.head.trainable_count, identity=self.identity))
            self.mark("completed", day=days[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("single", "fixed", "adaptive", "both"), default="both")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--days", type=int, choices=(38,76))
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--traffic-top-k", type=int, choices=(2, 3), default=2)
    quotas = parser.add_mutually_exclusive_group()
    quotas.add_argument("--uniform-dreams", action="store_true")
    quotas.add_argument("--half-uniform-dreams", action="store_true")
    parser.add_argument("--base-dreams", action="store_true")
    parser.add_argument("--base-lora", action="store_true")
    args = parser.parse_args()
    if args.base_lora and not args.base_dreams:
        parser.error("--base-lora requires --base-dreams")
    if args.base_dreams and not (args.arm == "adaptive" and args.half_uniform_dreams):
        parser.error("--base-dreams requires adaptive 50/50 quotas")
    if (args.uniform_dreams or args.half_uniform_dreams) and args.arm != "adaptive":
        parser.error("Dream quota options require --arm adaptive")
    torch.set_num_threads(1)
    for device in range(torch.cuda.device_count()):
        torch.cuda.set_per_process_memory_fraction(.85 if device==0 else .90, device)
    paths = [REFERENCE/"settings30.json", REFERENCE/"data30_gpt2-medium_T256.pt",
             MODEL/"model.safetensors", Path(run30.__file__)]
    for path in paths:
        if digest(path) != SHA[path.name]:
            raise ValueError(f"Unexpected digest for {path.name}")
    assert digest(MODEL/"tokenizer.json") == "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
    cfg = json.loads(paths[0].read_bytes())["A"]
    data = run30.load_data(paths[1])
    assert data["samples_of"] == "gpt2-medium" and cfg["day"] == 640 and cfg["rem"] == 160
    assert args.arm == "adaptive" and args.base_lora and args.base_dreams and args.half_uniform_dreams
    total = args.days if args.days is not None else 38
    days = list(range(1, total+1))
    if args.smoke:
        cfg.update(day=64, ref=16, pool=96, passes=1, rem=4 if args.arm == "adaptive" else 1)
        if args.half_uniform_dreams:
            cfg.update(pool=160, rem=7)
        if args.base_dreams:
            cfg.update(batch=4, pool=240, rem=48)
        days = [15, 27, 28]
    for arm in (("single","fixed") if args.arm == "both" else (args.arm,)):
        torch.manual_seed(args.seed)
        dump(OUT/"progress.json", dict(stage="loading_models", epoch=time()))
        experiment = Experiment(arm, cfg, data, args.seed, args.smoke, OUT/arm, args.traffic_top_k,
                                uniform_dreams=args.uniform_dreams, half_uniform_dreams=args.half_uniform_dreams,
                                base_dreams=args.base_dreams, base_lora=args.base_lora)
        experiment.identity.update(model="gpt2-xl", planned_days=total, adapter_ranks=[RANK]*6,
                                   generation_chunk=CHUNK, shared_lora=True, routed_k=2,
                                   shared_loss="base_teacher_top32_on_causal_mixture")
        if args.probe:
            from probe import check
            check(experiment)
        else:
            experiment.run(days, args.stop_after)
        del experiment
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
