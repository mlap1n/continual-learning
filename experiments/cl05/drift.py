"""Evaluate the fixed 257-token G0 original-model KL on final exports."""

import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from swift_training.continual_model import write_pool
from swift_training.continual_schedule import derive_seed

ROOT = Path("/matrix")
BASE = Path("/base")
ARMS = ("finetune_nodream", "finetune_free", "day_whole_morning_evening_once")
DEVICE = torch.device("cuda:0")


def load(path):
    return AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, use_safetensors=True, trust_remote_code=False,
        dtype=torch.float32, attn_implementation="sdpa"
    ).eval().to(DEVICE)


def log_probs(model, tokens):
    logits = model(tokens[:, :-1].to(DEVICE), use_cache=False).logits
    return logits.float().log_softmax(-1)


@torch.no_grad()
def measure():
    torch.use_deterministic_algorithms(True)
    output = {}
    for seed in (0, 1):
        base = load(BASE)
        sampling_seed = derive_seed(seed, 0, "original")
        tokens = write_pool(base, 64, window_tokens=257, burn_tokens=16,
                            seed=sampling_seed, chunk_size=32)
        reference = [log_probs(base, batch).cpu() for batch in tokens.split(2)]
        del base
        output[seed] = {
            "seed": sampling_seed, "input_window_tokens": 257, "count": 64,
            "sha256": hashlib.sha256(tokens.numpy().tobytes()).hexdigest(),
            "arms": {},
        }
        for arm in ARMS:
            root = ROOT / arm / f"seed-{seed}"
            attempt = (root / "completed-attempt").read_text().strip()
            model = load(root / f"attempt-{attempt}/output/export")
            total, positions = 0.0, 0
            for batch, expected in zip(tokens.split(2), reference, strict=True):
                actual = log_probs(model, batch)
                kl = F.kl_div(actual, expected.to(DEVICE), log_target=True, reduction="none").sum(-1)
                total += kl.double().sum().item()
                positions += kl.numel()
            output[seed]["arms"][arm] = total / positions
            del model
        del reference
    return output


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2, allow_nan=False))
