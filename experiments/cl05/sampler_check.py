"""Check the runner's one-token multinomial against the GPT-2 Medium softmax."""

import json
from pathlib import Path

from scipy.stats import chisquare
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = Path("/base")
PREFIX = "The experiment was repeated under the same conditions, and the results"
DRAWS = 10_000
SEED = 740581


@torch.no_grad()
def check():
    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(BASE, local_files_only=True, trust_remote_code=False,
                                                use_safetensors=True, dtype=torch.float32).eval()
    prefix = tokenizer(PREFIX, return_tensors="pt").input_ids
    probability = model(prefix, use_cache=False).logits[:, -1].float().softmax(-1)
    rng = torch.Generator(device="cpu").manual_seed(SEED)
    drawn = torch.cat([torch.multinomial(probability.expand(min(32, DRAWS - i), -1), 1, generator=rng)
                       for i in range(0, DRAWS, 32)]).flatten()
    frequency = torch.bincount(drawn, minlength=probability.size(-1))
    probabilities, ids = probability.flatten().double().sort(descending=True)
    probabilities /= probabilities.sum()
    observed, expected = [], []
    seen, mass = 0, 0.0
    for count, p in zip(frequency[ids].tolist(), probabilities.tolist(), strict=True):
        seen += count
        mass += p * DRAWS
        if mass >= 10:
            observed.append(seen)
            expected.append(mass)
            seen, mass = 0, 0.0
    observed[-1] += seen
    expected[-1] += mass
    chi2, p = chisquare(observed, expected)
    return {"model_size": "355M", "prefix": PREFIX, "prefix_tokens": prefix.flatten().tolist(), "seed": SEED,
            "draws": DRAWS, "buckets": len(observed), "min_expected": min(expected),
            "chi_square": float(chi2), "p_value": float(p), "threshold": 0.01, "passed": bool(p > 0.01)}


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, allow_nan=False))
