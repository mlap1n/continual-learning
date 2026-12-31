"""Run a paired uniform and KL-prioritized language switch on one GPU."""
import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM

from dreams import REFRESH, distill, draw, generate, rescore, schedule
from evaluate import DIRECTIONS, evaluate, print_results
from experts import calibrate, install
from prepare import MANIFEST, WEIGHTS, check_model, load_windows

MASK = dict(enumerate(MANIFEST["experts"], start=12))
LR = 1e-5


def lessons(direction):
    if direction == "nl-de":
        return ("nl_train", "de_train", "de_next")
    if direction == "de-nl":
        return ("de_reverse_train", "nl_reverse_train", "nl_reverse_next")
    raise ValueError(direction)


def text_order(seed, day, smoke):
    rng = torch.Generator().manual_seed(seed * 1000 + day)
    if smoke:
        return [torch.randperm(608, generator=rng)[:16]]
    return [torch.randperm(608, generator=rng) for _ in range(3)]


def update(model, params, optimizer, rows, teacher=None):
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for i in range(0, len(rows), 4):
        sl = slice(i, i + 4)
        x = rows[sl].cuda()
        logits = model(x[:, :-1], use_cache=False).logits
        if teacher is None:
            loss = F.cross_entropy(logits.flatten(0, 1), x[:, 1:].reshape(-1))
        else:
            loss = distill(logits, teacher[0][sl].cuda(), teacher[1][sl].cuda())
        loss = loss * (len(x) / len(rows))
        loss.backward()
        total += loss.item()
        del logits, loss
    grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    optimizer.step()
    return total, grad.item()


def train_day(model, params, optimizer, rows, passes, pool, arm, seed, day, smoke):
    counts = torch.zeros(len(pool[0]), dtype=torch.long)
    rng = torch.Generator().manual_seed(seed * 1000 + day + 100)
    scores = None
    refreshes = []
    real = dreams = 0
    for event, payload in schedule(passes, 1 if smoke else 160, smoke=smoke):
        if event == "text":
            update(model, params, optimizer, rows[payload])
            real += 1
        elif event == "refresh":
            if arm == "K":
                scores = rescore(model, pool)
                refreshes.append(payload)
                print(arm, "day", day, "KL refresh", payload, "mean", float(scores.mean()))
        else:
            if arm == "K" and scores is None:
                raise RuntimeError("Dreams sampled before KL refresh")
            idx = draw(counts, 16, scores, rng)
            update(model, params, optimizer, pool[0][idx], (pool[1][idx], pool[2][idx]))
            dreams += 1
    expected = (1, 2) if smoke else (114, 274)
    expected_refresh = ((1, 0), (1, 1)) if smoke else REFRESH
    if (real, dreams) != expected or (arm == "K" and tuple(refreshes) != expected_refresh):
        raise RuntimeError("Incomplete day")
    if counts.sum() != dreams * 16 or counts.max() > 5:
        raise RuntimeError("Replay budget violated")


def save_checkpoint(path, identity, params, optimizer, seconds):
    state = dict(identity=identity, weights=[p.detach().cpu() for p in params],
                 optimizer=optimizer.state_dict(), seconds=seconds)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def restore(path, identity, params, optimizer):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["identity"] != identity:
        raise ValueError(f"Incompatible checkpoint {path}")
    with torch.no_grad():
        for param, weights in zip(params, state["weights"], strict=True):
            param.copy_(weights)
    optimizer.load_state_dict(state["optimizer"])
    return state["seconds"]


def run_trial(folder, model, data, allowed, params, direction, seed, smoke):
    # All random operations have their own seed. Loading a checkpoint does not change later draws.
    folder.mkdir(exist_ok=True, parents=True)
    files = ("train.py", "experts.py", "dreams.py", "evaluate.py", "prepare.py", "wikipedia.py", "download.py", "windows.json")
    code = hashlib.sha256(b"".join(Path(__file__).with_name(f).read_bytes() for f in files))
    config = dict(direction=direction, seed=seed, smoke=smoke, code=code.hexdigest(),
                  model=MANIFEST["revision"], windows=MANIFEST["sha256"], mask=MASK)
    optimizer = torch.optim.Adam(params, lr=LR, foreach=False)
    first, second, third = lessons(direction)
    switch = folder / "switch.pt"
    origin = dict(config, arm="switch", day=1)
    if not switch.exists():
        if any(folder.glob("*-day-*.pt")):
            raise RuntimeError("Missing day 1 checkpoint")
        for step, ix in enumerate(torch.cat(text_order(seed, 1, smoke)).split(16)):
            loss, grad = update(model, params, optimizer, data[first][ix])
            if step == 0:
                print("First real batch", loss, "gradient norm", grad)
        save_checkpoint(switch, origin, params, optimizer, 0.0)
    restore(switch, origin, params, optimizer)
    weights = {"switch": [p.detach().cpu() for p in params]}
    work = {}
    shared = None
    for arm in ("B", "K"):
        restore(switch, origin, params, optimizer)
        work[arm] = 0.0
        for day, split in enumerate((second, third), start=2):
            path = folder / f"{arm}-day-{day}.pt"
            identity = dict(config, arm=arm, day=day)
            if path.exists():
                seconds = restore(path, identity, params, optimizer)
            else:
                if day == 2 and (folder / f"{arm}-day-3.pt").exists():
                    raise RuntimeError("Missing predecessor")
                torch.cuda.synchronize()
                start = monotonic()
                if day == 2 and shared is not None:
                    pool, generation = shared
                else:
                    print("Generating", arm, "day", day)
                    pool = generate(model, allowed, seed * 1000 + day + 200, smoke=smoke)
                    torch.cuda.synchronize()
                    generation = monotonic() - start
                    if day == 2:
                        shared = (pool, generation)
                started = monotonic()
                train_day(model, params, optimizer, data[split], text_order(seed, day, smoke),
                          pool, arm, seed, day, smoke)
                torch.cuda.synchronize()
                # Charge each method once for its day 2 teacher even when generated together.
                seconds = monotonic() - started + generation
                save_checkpoint(path, identity, params, optimizer, seconds)
                del pool
            expected = (1 if smoke else 114) + (day - 1) * (3 if smoke else 388)
            if any(int(optimizer.state[p]["step"]) != expected for p in params):
                raise RuntimeError("Unexpected Adam step count")
            work[arm] += seconds
            print(direction, seed, arm, "day", day, "work seconds", round(seconds, 1))
        weights[arm] = [p.detach().cpu() for p in params]
    optimizer.zero_grad(set_to_none=True)
    result = dict(direction=direction, seed=seed, smoke=smoke, protocol=code.hexdigest(),
                  work_seconds=work,
                  scores=evaluate(model, params, weights, data, smoke))
    tmp = folder / "result.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
    tmp.replace(folder / "result.json")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direction", choices=DIRECTIONS)
    parser.add_argument("--seed", type=int, choices=range(3))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--calibrate-only", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    check_model()
    data = load_windows()
    model = AutoModelForCausalLM.from_pretrained(
        WEIGHTS, dtype=torch.float32, local_files_only=True,
        attn_implementation="eager", device_map={"": "cuda:0"},
    ).eval()
    model.requires_grad_(False)
    mask = calibrate(model, data)
    print("Selected experts", list(mask.values()))
    if args.calibrate_only:
        return
    if mask != MASK:
        raise ValueError(f"Calibration differs from the pinned dump selection: {mask}")
    params = [p for pair in install(model, mask) for p in pair]
    if sum(p.numel() for p in model.parameters() if p.requires_grad) != 18_874_368:
        raise RuntimeError("Wrong number of trainable weights")
    initial = [p.detach().cpu() for p in params]
    vocab = min(model.config.vocab_size, MANIFEST["tokenizer_size"])
    allowed = torch.tensor(sorted(set(range(vocab)) - set(MANIFEST["special"])), device="cuda")
    results = []
    for direction in (DIRECTIONS if args.direction is None else [args.direction]):
        for seed in (range(3) if args.seed is None else [args.seed]):
            with torch.no_grad():
                for p, w in zip(params, initial, strict=True):
                    p.copy_(w)
            root = Path("/tmp/smoke") if args.smoke else Path("/out")
            trial = root / f"{direction}-{seed}"
            results.append(run_trial(trial, model, data, allowed, params, direction, seed, args.smoke))
    print_results(results)
    if args.smoke:
        print("Smoke checks passed for", len(results), "pair(s)")


if __name__ == "__main__":
    main()
