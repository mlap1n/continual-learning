"""Score frozen GPT-2 checkpoints on the independent Run 30 benchmark."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM

from windows import benchmark, digest

CHECKPOINT = Path("/checkpoint")


def load_model(path, device):
    return AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, local_files_only=True, use_safetensors=True,
        attn_implementation="sdpa",
    ).eval().requires_grad_(False).to(device)


def score_hf(model, rows):
    values = []
    for part in rows.split(4):
        ids = part.to(model.device, dtype=torch.long)
        logits = model(ids[:, :-1], use_cache=False).logits
        values.extend(F.cross_entropy(logits.transpose(1, 2), ids[:, 1:],
                                      reduction="none").mean(1).tolist())
    return {"full_nll": values}


def adapter_scorer(model, family, saved):
    from adaptive_router import AdaptiveRouter, mixture_logp
    from fixed_core import Centroids, DOMAINS, LoRAHead, PREFIX

    state = saved["adapters"]
    blocks = family in ("xl-shared-all", "xl-shared-ffn")
    shared = family.startswith("xl-shared-")
    experts = len(DOMAINS)
    if blocks:
        from block_eval import expert_scores
        from block_lora import Bank, patch

        ranks = [state[f"{i}.0.down.weight"].shape[0] for i in range(experts + 1)]
        bank = Bank(patch(model), ranks, model.device)
        run_scores = lambda rows: expert_scores(model, bank.adapters, rows)
    else:
        from adaptive_eval import expert_scores

        ranks = [state[f"{i}.down.weight"].shape[0] for i in range(
            sum(name.endswith(".down.weight") for name in state)
        )]
        bank = LoRAHead(model.lm_head, ranks)
        run_scores = lambda rows: expert_scores(model, bank, rows)
    bank.adapters.load_state_dict(state)
    bank.requires_grad_(False).eval()
    adaptive = saved["identity"]["arm"] == "adaptive"
    router = (
        AdaptiveRouter(experts, model.config.n_embd, 257, admit_base=len(ranks) == experts + 1 and not shared)
        if adaptive else Centroids(experts, model.config.n_embd)
    )
    router.load_state_dict(saved["router"])
    router.eval()

    def score(domain, rows):
        metrics = defaultdict(list)
        target = DOMAINS.index(domain) if domain in DOMAINS else None
        edge = PREFIX - 1
        for features, logp, base, *prefix in run_scores(rows):
            prefix = prefix[0] if prefix else base
            metrics["base_full_nll"].extend((-base.mean(1)).tolist())
            if shared:
                metrics["shared_full_nll"].extend((-prefix.mean(1)).tolist())
            if target is not None and len(ranks) > 1:
                metrics["known_domain_full_nll"].extend((-logp[:, target].mean(1)).tolist())
            if adaptive:
                routes = [(f"top{k}", *router.choose(features, k)) for k in (1, 2, 3)]
            elif len(ranks) == 1:
                metrics["single_full_nll"].extend((-logp[:, 0].mean(1)).tolist())
                continue
            else:
                ids = router.choose(features).reshape(-1, 1)
                # Fall back to the base when no centroid has been observed.
                routed = torch.where(ids >= 0, logp[torch.arange(len(ids)), ids.flatten().clamp_min(0)], base)
                routes = [("centroid", torch.zeros_like(ids), torch.zeros_like(ids, dtype=base.dtype))]
                logp = routed.unsqueeze(1)
            for name, ids, weights in routes:
                tail = mixture_logp(logp[:, :, edge:], ids, weights)
                combined = torch.cat((prefix[:, :edge], tail), dim=1)
                metrics[f"{name}_full_nll"].extend((-combined.mean(1)).tolist())
                metrics[f"{name}_suffix_nll"].extend((-tail.mean(1)).tolist())
        return dict(metrics)

    return score


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--format", default="hf")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.format == "hf":
        if (CHECKPOINT / "model.safetensors.index.json").exists():
            index = json.loads((CHECKPOINT / "model.safetensors.index.json").read_bytes())
            paths = [CHECKPOINT / name for name in sorted(set(index["weight_map"].values()))]
        else:
            paths = [CHECKPOINT / "model.safetensors"]
        model = load_model(CHECKPOINT, args.device)
        scorer = lambda _name, rows: score_hf(model, rows)
        day = None
    elif args.format == "peft":
        paths = [CHECKPOINT / "adapter_model.safetensors", Path("/model/model.safetensors")]
        model = load_model(Path("/model"), args.device)
        model.load_adapter(CHECKPOINT, is_trainable=False)
        model.eval().requires_grad_(False)
        scorer = lambda _name, rows: score_hf(model, rows)
        day = None
    elif args.format == "medium-state":
        paths = [CHECKPOINT, Path("/model/model.safetensors")]
        saved = torch.load(CHECKPOINT, weights_only=True, mmap=True, map_location="cpu")
        model = load_model(Path("/model"), args.device)
        model.transformer.load_state_dict(saved["expert"]["full"])
        scorer = lambda _name, rows: score_hf(model, rows)
        day = saved["day"]
    else:
        paths = [CHECKPOINT, Path("/model/model.safetensors")]
        saved = torch.load(CHECKPOINT, weights_only=True, mmap=True, map_location="cpu")
        model = load_model(Path("/model"), args.device)
        scorer = adapter_scorer(model, args.format, saved)
        day = saved["records"][-1]["day"]
    sets = {}
    for name, rows in benchmark():
        if args.smoke:
            rows = rows[:1]
        values = scorer(name, rows)
        sets[name] = dict(windows=len(rows), nll={k: mean(v) for k, v in values.items()}, per_window=values)
        print(name, sets[name]["nll"], flush=True)
    metadata = dict(benchmark="run30-fresh-v1-smoke" if args.smoke else "run30-fresh-v1", units="nats/token", day=day, format=args.format,
                    weights_sha256={str(path): digest(path) for path in paths})
    pending = Path("/output/scores.pending")
    pending.write_text(json.dumps({**metadata, "sets": sets}, indent=2, allow_nan=False) + "\n")
    pending.replace("/output/scores.json")


if __name__ == "__main__":
    main()
