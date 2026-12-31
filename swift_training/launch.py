"""Resolve a recipe and its inputs into reproducible Swift and Docker commands."""

from dataclasses import dataclass
import csv
import hashlib
import io
import json
from pathlib import Path

from .continual_schedule import ARMS

ROOT = Path(__file__).resolve().parents[1]
REBUILD_WEIGHTS = {
    "607a30d783dfa663caf39e06633721c8d4cfcd7e": "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
    "6dcaa7a952f72f9298047fd5137cd6e4f05f41da": "fc5a354a19255ad494f3d71549390baca1ccf61d1d822b9408971705c687c9cd",
}
DEFAULT_IMAGE = "continual-learning:cu126"


@dataclass(frozen=True)
class Mount:
    source: Path
    target: str
    readonly: bool = True

    def docker(self):
        buffer = io.StringIO()
        fields = ["type=bind", f"src={self.source}", f"dst={self.target}"]
        if self.readonly:
            fields.append("readonly")
        csv.writer(buffer).writerow(fields)
        return buffer.getvalue().removesuffix("\r\n")


@dataclass(frozen=True)
class LaunchPlan:
    name: str
    profile: str
    image: str
    cards: tuple
    min_cc: tuple
    distributed: bool
    offline: bool
    mounts: tuple
    swift: tuple


def _flags(options):
    result = []
    for key, value in options.items():
        result.append(f"--{key}")
        for item in value if isinstance(value, (tuple, list)) else (value,):
            result.append(str(item).lower() if isinstance(item, bool) else str(item))
    return result


def build_continual_plan(*, model, train, protocol=None, arm="day_whole_morning_evening_once",
                         seed=42, cards=(0,), days=1, stop_after_day=None, micro_batch=2,
                         tokenizer=None, resume=None, image=None):
    """Mount pinned local inputs for the native GPT-2 continual runner."""
    if len(cards) > 1 or any(gpu < 0 for gpu in cards):
        raise ValueError("gpt2-continual uses one GPU or --cpu")
    model = Path(model).expanduser().resolve(strict=True)
    train = Path(train).expanduser().resolve(strict=True)
    default_protocol = ROOT / "recipes/gpt2-continual-v1.json"
    protocol = Path(protocol or default_protocol).expanduser().resolve(strict=True)
    metadata = json.loads((model / "config.json").read_text(encoding="utf-8"))
    settings = json.loads(protocol.read_text(encoding="utf-8"))
    if not (train / "manifest.json").is_file():
        raise ValueError("gpt2-continual requires a prepared dataset directory with manifest.json")
    if metadata.get("model_type") != "gpt2" or metadata.get("vocab_size") != settings["vocab_size"]:
        raise ValueError("model must be GPT-2 with the protocol's vocabulary size")
    dream = settings["dream"]
    if max(settings["window_tokens"] - 1,
           dream["prediction_tokens"] + dream["burn_tokens"] + 1) > metadata["n_positions"]:
        raise ValueError("text or dream context exceeds the GPT-2 position limit")
    if arm not in ARMS or arm not in settings["arms"]:
        raise ValueError("choose an arm listed in the continual protocol")
    if not 1 <= days <= sum(count for count, _ in settings["phases"]):
        raise ValueError("--days must fit the continual protocol")
    if not 1 <= micro_batch <= settings["settings"]["batch_size"]:
        raise ValueError("--micro-batch must fit the protocol batch size")

    mounts = [Mount(model, "/inputs/model"), Mount(train, "/inputs/train"),
              Mount(protocol, "/inputs/protocol.json"),
              Mount(ROOT / "swift_training", "/workspace/swift_training")]
    options = {"model": "/inputs/model", "data": "/inputs/train", "protocol": "/inputs/protocol.json",
               "output": "/run/output", "arm": arm, "seed": seed, "days": days,
               "micro_batch": micro_batch, "device": "cuda" if cards else "cpu"}
    if settings["id"] == "gpt2-rebuild-20261127-v1":
        revision_file = model / "huggingface-revision.txt"
        revision = revision_file.read_text().strip() if revision_file.is_file() else None
        if revision not in settings["models"].values():
            raise ValueError("the pinned GPT-2 protocol requires a model snapshot with its recorded Hub revision")
        reference = ROOT / "recipes/gpt2-continual-v1.manifest.json"
        mounts.append(Mount(reference, "/inputs/expected-manifest.json"))
        options["expected_manifest"] = "/inputs/expected-manifest.json"
        options["expected_weights_sha256"] = REBUILD_WEIGHTS[revision]
    if tokenizer is not None:
        path = Path(tokenizer).expanduser().resolve(strict=True)
        if not path.is_dir():
            raise ValueError("--tokenizer requires a local directory")
        mounts.append(Mount(path, "/inputs/tokenizer"))
        options["tokenizer"] = "/inputs/tokenizer"
    completed_day = 0
    if resume is not None:
        path = Path(resume).expanduser().resolve(strict=True)
        if not (path / "checkpoint.json").is_file() or not (path / "training_state.pt").is_file():
            raise ValueError("resume requires a day checkpoint containing checkpoint.json and training_state.pt")
        completed_day = json.loads((path / "checkpoint.json").read_text())["completed_day"]
        if not isinstance(completed_day, int) or not 0 < completed_day <= days:
            raise ValueError("--days cannot be earlier than the day recorded by the checkpoint")
        mounts.append(Mount(path, "/inputs/resume"))
        options["resume"] = "/inputs/resume"
    if stop_after_day is not None:
        if not completed_day < stop_after_day < days:
            raise ValueError("--stop-after-day must be after the checkpoint and before --days")
        options["stop_after_day"] = stop_after_day
    command = ("python", "-B", "-m", "swift_training.continual_run", *(arg.replace("_", "-")
               if arg.startswith("--") else arg for arg in _flags(options)))
    return LaunchPlan("gpt2-continual", "cuda", image or DEFAULT_IMAGE, tuple(cards),
                      (6, 1), False, True, tuple(mounts), command)
