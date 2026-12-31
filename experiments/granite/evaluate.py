"""Evaluate the paired endpoints on identical prefixes, using the full vocabulary."""
import json
from pathlib import Path
from statistics import mean

import torch

SETS = ("nl", "de", "wiki", "c4")
DIRECTIONS = ("nl-de", "de-nl")


def divergence(reference, current):
    # Limit temporary FP64 tensors to 64 positions, including on an 11 GB GPU.
    total = reference.new_zeros(len(reference))
    for p, q in zip(reference.split(64, 1), current.split(64, 1), strict=True):
        total += ((p - q) * p.exp()).sum((1, 2))
    return total / reference.size(1)


def metrics(tokens, log_probs, day1):
    ce = -log_probs.gather(-1, tokens[:, 1:, None]).squeeze(-1).mean(1)
    return torch.stack((ce, divergence(day1, log_probs)), dim=1)


@torch.inference_mode()
def evaluate(model, params, checkpoints, data, smoke):
    """Reuse the same switch prediction for B and K, without caching vocabulary logits."""
    def predict(x, weights):
        for param, weight in zip(params, weights, strict=True):
            param.copy_(weight)
        logits = model(x[:, :-1], use_cache=False).logits
        return torch.log_softmax(logits, dim=-1, dtype=torch.float64)

    result = {}
    weights = {k: [w.cuda() for w in values] for k, values in checkpoints.items()}
    for name in SETS:
        values = {k: [] for k in weights}
        rows = data[name][:4] if smoke else data[name]
        for x in rows.split(4):
            x = x.cuda()
            ref = predict(x, weights["switch"])
            for k, w in weights.items():
                q = ref if k == "switch" else predict(x, w)
                values[k].append(metrics(x, q, ref).cpu())
                del q
            del ref
        result[name] = {}
        for k, parts in values.items():
            vals = torch.cat(parts)
            if not torch.isfinite(vals).all() or vals.min() < -1e-12:
                raise RuntimeError("Invalid benchmark scores")
            ce, kl = vals.mean(0).tolist()
            result[name][k] = {"ce": ce, "kl": kl}
        print("Scored", name, len(rows), "windows")
    return result


def summarize(results):
    rows = []
    for trial in results:
        old, new = trial["direction"].split("-")
        scores = trial["scores"]
        for arm in ("B", "K"):
            first = scores[old][arm]
            rows.append(dict(
                direction=trial["direction"], seed=trial["seed"], arm=arm,
                first_delta=first["ce"] - scores[old]["switch"]["ce"],
                first_kl=first["kl"],
                second_gain=scores[new]["switch"]["ce"] - scores[new][arm]["ce"],
                minutes=trial["work_seconds"][arm] / 60,
            ))
    return rows


def print_results(results):
    rows = summarize(results)
    print("Direction   Seeds  Arm   First ΔCE   First KL   Second gain   Minutes")
    groups = sorted({r["direction"] for r in rows})
    if len(groups) == 2:
        groups.append("both")
    for direction in groups:
        for arm in ("B", "K"):
            items = [r for r in rows if r["arm"] == arm and direction in (r["direction"], "both")]
            ce, kl, gain, minutes = [
                mean(r[key] for r in items)
                for key in ("first_delta", "first_kl", "second_gain", "minutes")
            ]
            print(f"{direction:10} {len(items):>5}  {arm:>3}  {ce:+10.6f}  "
                  f"{kl:9.6f}  {gain:12.6f}  {minutes:8.1f}")


def load_results(root):
    """Keep short tests, duplicate trials and mixed protocols out of the report."""
    results = []
    for direction in DIRECTIONS:
        for seed in range(3):
            path = root / f"{direction}-{seed}" / "result.json"
            if not path.is_file():
                raise FileNotFoundError(f"Finish training {direction} seed {seed} first")
            trial = json.loads(path.read_text())
            if trial["smoke"] or (trial["direction"], trial["seed"]) != (direction, seed):
                raise ValueError(f"Wrong trial in {path}")
            if results and trial["protocol"] != results[0]["protocol"]:
                raise ValueError(f"Different Granite protocol in {path}")
            results.append(trial)
    return results


if __name__ == "__main__":
    print_results(load_results(Path("/out")))
