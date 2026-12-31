"""Create synthetic inputs for an offline continual runner smoke test."""

import json
from pathlib import Path
import sys

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from swift_training.continual_data import audit_snapshot


def create_fixture(root, days=2):
    if not 2 <= days <= 5:
        raise ValueError("the tiny fixture supports two to five days")
    root.mkdir(exist_ok=False)
    model_dir = root / "model"
    data_dir = root / "data"
    data_dir.mkdir()
    torch.manual_seed(21)
    config = GPT2Config(vocab_size=64, n_positions=32, n_embd=16, n_head=2, n_layer=1,
                        bos_token_id=63, eos_token_id=63)
    GPT2LMHeadModel(config).save_pretrained(model_dir)
    vocab = {f"t{i}": i for i in range(63)} | {"<|endoftext|>": 63}
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="t0")),
                                        unk_token="t0", eos_token="<|endoftext|>", bos_token="<|endoftext|>")
    tokenizer.save_pretrained(model_dir)
    protocol = {
        "id": "continual-tiny", "window_tokens": 9, "vocab_size": 64, "eos_token_id": 63,
        "held_out_span": 4, "day_windows": 8,
        "arms": ["day_whole_morning_evening_once", "day_whole_ema_2day"],
        "settings": {"held_out_windows": 2, "batch_size": 2, "passes": 2, "repeat_gap": 1,
                     "stretch_arrivals": 2, "pool_size": 8, "held_dreams": 4, "block_steps": 2},
        "dream": {"prediction_tokens": 5, "burn_tokens": 2, "top_k": 32, "ema_tau": 4},
        "optimizer": {"name": "Adam", "learning_rate": 3e-5, "clip_norm": 1.0,
                      "dtype": "float32", "dropout": 0.0},
        "phases": [[days, {"code": 8}]],
        "sources": {"code": {"validation_windows": 2}, "web": {"role": "evaluation", "windows": 1}},
    }
    held = max(35, days * 8 + 1)
    for key, rows in {
        "code": [(i + 2, [i + 1] * 8 + [63]) for i in range(days * 8)],
        "code_val": [(0, [held] * 8 + [63]), (1, [held + 1] * 8 + [63])],
        "web": [(0, [held + 2] * 8 + [63])],
    }.items():
        (data_dir / f"{key}.jsonl").write_text(
            "".join(json.dumps({"documents": [n], "input_ids": row}) + "\n" for n, row in rows)
        )
    (root / "protocol.json").write_text(json.dumps(protocol))
    (data_dir / "manifest.json").write_text(json.dumps(audit_snapshot(data_dir, protocol)))


if __name__ == "__main__":
    create_fixture(Path(sys.argv[1]), *map(int, sys.argv[2:]))
