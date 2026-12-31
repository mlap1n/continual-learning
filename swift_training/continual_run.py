"""Execute a pinned continual GPT-2 experiment inside the project container."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import contextmanager
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .continual_data import domain_slices, load_verified_snapshot
from .continual_model import dream_cross_entropy, next_tokens, teacher_topk, update_ema, write_pool
from .continual_retention import prune_published_checkpoints
from .continual_schedule import ARMS, Settings, derive_seed, plan_day
from .continual_state import make_identity, read_checkpoint, restore_checkpoint, save_checkpoint, write_json


def arguments():
    cli = ArgumentParser(description=__doc__)
    for name in ("model", "data", "protocol", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("tokenizer", "resume", "expected-manifest"):
        cli.add_argument(f"--{name}", type=Path)
    cli.add_argument("--expected-weights-sha256")
    cli.add_argument("--arm", choices=ARMS, required=True)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--days", type=int, required=True)
    cli.add_argument("--stop-after-day", type=int)
    cli.add_argument("--micro-batch", type=int, required=True)
    cli.add_argument("--device", choices=("cpu", "cuda"), required=True)
    return cli.parse_args()


class ContinualTrainer:
    def __init__(self, model, optimizer, protocol, device, micro_batch, ema=None):
        self.model = model
        self.optimizer = optimizer
        self.protocol = protocol
        self.device = device
        self.micro_batch = micro_batch
        self.ema = ema
        self.dream = protocol["dream"]
        self.times = defaultdict(float)
        self.step = 0

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @contextmanager
    def time_phase(self, phase):
        self.sync()
        started = time.perf_counter()
        try:
            yield
        finally:
            self.sync()
            self.times[phase] += time.perf_counter() - started

    def sample(self, writer, count, seed):
        return write_pool(writer, count, window_tokens=self.dream["prediction_tokens"] + 1,
                          burn_tokens=self.dream["burn_tokens"], seed=seed,
                          chunk_size=self.dream.get("sample_chunk", 32))

    @torch.no_grad()
    def targets(self, teacher, windows):
        values, indices = [], []
        for batch in windows.split(self.micro_batch):
            scores = teacher_topk(teacher, batch, self.dream["top_k"])
            values.append(scores.values.cpu())
            indices.append(scores.indices.cpu())
        return torch.cat(values), torch.cat(indices)

    @torch.no_grad()
    def reference(self, writer, windows):
        logits = []
        for batch in windows.split(self.micro_batch):
            x, _ = next_tokens(batch.to(self.device))
            logits.append(writer(x, use_cache=False).logits.log_softmax(-1).cpu())
        return windows, logits

    @torch.no_grad()
    def kl(self, reference):
        if reference is None:
            return None
        windows, reference_logits = reference
        divergence, count = 0.0, 0
        for batch, teacher in zip(windows.split(self.micro_batch), reference_logits, strict=True):
            x, _ = next_tokens(batch.to(self.device))
            probs = self.model(x, use_cache=False).logits.log_softmax(-1)
            per_token = F.kl_div(probs, teacher.to(self.device), log_target=True, reduction="none").sum(-1)
            divergence += per_token.sum().item()
            count += per_token.numel()
        return max(0.0, divergence / count)

    @torch.no_grad()
    def cross_entropy(self, windows):
        total, count = 0.0, 0
        for batch in windows.split(self.micro_batch):
            x, labels = next_tokens(batch.to(self.device))
            logits = self.model(x, use_cache=False).logits
            total += F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum").item()
            count += labels.numel()
        return total / count

    def update(self, windows, targets=None):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        losses = []
        for start in range(0, len(windows), self.micro_batch):
            rows = windows[start:start + self.micro_batch]
            x, labels = next_tokens(rows.to(self.device))
            logits = self.model(x, use_cache=False).logits
            if targets is None:
                loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
            else:
                values, indices = (part[start:start + len(rows)] for part in targets)
                loss = dream_cross_entropy(logits, values, indices)
            loss = loss * (len(rows) / len(windows))
            loss.backward()
            losses.append(loss.detach())
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.protocol["optimizer"]["clip_norm"],
                                       error_if_nonfinite=True)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.model.eval()
        if self.ema is not None:
            update_ema(self.ema, self.model, tau=self.dream["ema_tau"], step_succeeded=True)
        self.step += 1
        return sum(losses).item()

    def memory(self):
        if self.device.type == "cpu":
            return []
        return [{"cuda_index": self.device.index or 0,
                 "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
                 "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device)}]

    def train_day(self, day, plan, windows, held, original, telemetry):
        self.times.clear()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        holdout = windows[list(plan.held_out)]
        losses = defaultdict(list)
        pools, probes = [], {}
        anchor = None
        writer = self.ema if plan.anchor == "ema" else self.model
        cached = None
        for event in plan.events:
            if event.kind == "anchor":
                if event.count:
                    with self.time_phase("generation"):
                        samples = self.sample(writer, event.count, event.seed)
                    with self.time_phase("targets"):
                        anchor = self.reference(writer, samples)
            elif event.kind == "pool":
                with self.time_phase("generation"):
                    pool = self.sample(writer, event.count, event.seed)
                pools.append({
                    "count": len(pool),
                    "sha256": hashlib.sha256(pool.numpy().tobytes()).hexdigest(),
                    "distinct_token_fraction": sum(len(row.unique()) for row in pool) / pool.numel(),
                })
                if self.ema is None:
                    with self.time_phase("targets"):
                        cached = self.targets(writer, pool)
            elif event.kind == "probe":
                with self.time_phase("evaluation"):
                    probes[event.label] = {"day_holdout_ce": self.cross_entropy(holdout)}
                    if "web" in held:
                        probes[event.label]["web_ce"] = self.cross_entropy(held["web"])
            else:
                indices = list(event.indices)
                targets = None
                if event.kind == "dream":
                    batch = pool[indices]
                    if cached is None:
                        with self.time_phase("targets"):
                            targets = self.targets(writer, batch)
                    else:
                        targets = tuple(part[indices] for part in cached)
                else:
                    batch = windows[indices]
                start = self.times[event.kind]
                with self.time_phase(event.kind):
                    loss = self.update(batch, targets)
                losses[event.kind].append(loss)
                telemetry.write(json.dumps({
                    "step": self.step, "day": day, "kind": event.kind, "phase": event.phase,
                    "loss": loss, "seconds": self.times[event.kind] - start, "devices": self.memory(),
                }, allow_nan=False) + "\n")

        with self.time_phase("evaluation"):
            held_ce = {name: self.cross_entropy(rows) for name, rows in held.items() if name != "web"}
            if "web" in held:
                held_ce["web"] = probes["1"]["web_ce"]
            anchor_kl = self.kl(anchor)
            original_kl = self.kl(original)
        order = json.dumps(asdict(plan), sort_keys=True, separators=(",", ":"))
        return {
            "day": day, "schedule_sha256": hashlib.sha256(order.encode()).hexdigest(),
            "text_steps": len(losses["text"]), "dream_steps": len(losses["dream"]),
            "mean_loss": {name: sum(values) / len(values) for name, values in losses.items() if values},
            "held_out_ce_nats": held_ce, "probes": probes, "anchor_kl": anchor_kl,
            "original_drift_kl": original_kl, "pools": pools, "phase_wall_seconds": dict(self.times),
            "devices": self.memory(),
        }


def load_model_and_tokenizer(args, protocol, device):
    files = protocol.get("tokenizer", {}).get("files", {})
    tokenizer_dir = args.tokenizer or args.model
    for filename, digest in files.items():
        with (tokenizer_dir / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"tokenizer digest does not match the protocol: {filename}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True, trust_remote_code=False)
    if len(tokenizer) != protocol["vocab_size"] or tokenizer.eos_token_id != protocol["eos_token_id"]:
        raise ValueError("tokenizer vocabulary or EOS does not match the protocol")
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, use_safetensors=True,
                                                attn_implementation="sdpa", dtype=torch.float32, trust_remote_code=False)
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    if device.type == "cuda":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model.eval(), tokenizer


def export_model(output, model, tokenizer):
    with TemporaryDirectory(prefix=".export-", dir=output.parent) as work:
        staged = Path(work) / "model"
        model.save_pretrained(staged, safe_serialization=True)
        tokenizer.save_pretrained(staged)
        staged.rename(output)


def run(args):
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    settings = Settings(day_windows=protocol["day_windows"], **protocol["settings"])
    options = protocol["optimizer"]
    if (options["name"], options["dtype"], options["dropout"]) != ("Adam", "float32", 0.0):
        raise ValueError("the continual runner requires Adam, FP32 and zero dropout")
    if not 1 <= args.micro_batch <= settings.batch_size or args.arm not in protocol["arms"]:
        raise ValueError("micro-batch or arm does not match the protocol")
    days = list(domain_slices(protocol["phases"], settings.day_windows))
    if not 1 <= args.days <= len(days):
        raise ValueError("requested days exceed the protocol")
    snapshot, training, held = load_verified_snapshot(args.data, protocol, args.expected_manifest)
    identity = make_identity(args, snapshot)
    checkpoint = read_checkpoint(args.resume, identity, args.days) if args.resume else None
    completed = checkpoint["completed_day"] if checkpoint else 0
    if args.stop_after_day is not None and not completed < args.stop_after_day < args.days:
        raise ValueError("the pause must be between the completed day and the final target day")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    model, tokenizer = load_model_and_tokenizer(args, protocol, device)
    model.to(device)
    arm_mode, _, _ = ARMS[args.arm]
    ema = copy.deepcopy(model).eval().requires_grad_(False) if arm_mode == "ema" else None
    optimizer = torch.optim.Adam(model.parameters(), lr=options["learning_rate"], foreach=False)
    trainer = ContinualTrainer(model, optimizer, protocol, device, args.micro_batch, ema)
    training = {key: torch.tensor(rows, dtype=torch.long) for key, rows in training.items()}
    held = {key: torch.tensor(rows, dtype=torch.long) for key, rows in held.items()}
    original = None
    if settings.held_dreams:
        with trainer.time_phase("baseline_generation"):
            samples = trainer.sample(model, settings.held_dreams, derive_seed(args.seed, 0, "original"))
        with trainer.time_phase("baseline_targets"):
            original = trainer.reference(model, samples)
    with trainer.time_phase("baseline_evaluation"):
        baseline = {key: trainer.cross_entropy(rows) for key, rows in held.items()}
    startup = dict(trainer.times)

    history = []
    if checkpoint:
        restore_checkpoint(args.resume, model, optimizer, ema)
        trainer.step = checkpoint["step"]
        history = checkpoint["history"]
    args.output.mkdir(exist_ok=False)
    report = {"identity": identity, "baseline_held_out_ce_nats": baseline, "startup_wall_seconds": startup,
              "resumed_from_day": completed, "days": history}
    if checkpoint:
        report["resumed_from_project_sha256"] = checkpoint["identity"]["project_sha256"]
    write_json(args.output / "report.json", report)
    with (args.output / "telemetry-rank0.jsonl").open("w", encoding="utf-8") as telemetry:
        for day in range(completed + 1, args.days + 1):
            plan = plan_day(args.arm, seed=args.seed, day=day, settings=settings)
            windows = torch.cat([training[key][start:end] for key, (start, end) in days[day - 1].items()])
            metrics = trainer.train_day(day, plan, windows, held, original, telemetry)
            history.append(metrics)
            telemetry.flush()
            path = save_checkpoint(args.output / "checkpoints", identity, model, optimizer, ema, history, trainer.step)
            write_json(args.output / "report.json", report)
            prune_published_checkpoints(path.parent, identity)
            print(f"Day {day} complete, {trainer.step} total steps, checkpoint {path.name}", flush=True)
            if day == args.stop_after_day:
                print("Paused at a completed day boundary", flush=True)
                return 130

    export_model(args.output / "export", model, tokenizer)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(run(arguments()))
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
