"""Pinned GPT-2 profiles for the paired Run 30 GPU experiments."""
from dataclasses import dataclass
import os


@dataclass(frozen=True)
class ModelProfile:
    revision: str
    weights_sha256: str
    layers: int
    train_microbatch: int
    eval_microbatch: int
    vram_fraction: float


PROFILES = {
    "medium": ModelProfile(
        "6dcaa7a952f72f9298047fd5137cd6e4f05f41da",
        "fc5a354a19255ad494f3d71549390baca1ccf61d1d822b9408971705c687c9cd",
        24, 3, 4, 0.54,
    ),
    "xl": ModelProfile(
        "15ea56dee5df4983c59b2538573817e1667135e2",
        "0f8b28eb05a8075f48b61b6f35332978c74fc7763fa9fb4051a1c30511736a6a", 48, 1, 2, 0.625,
    ),
}
MODEL_SIZE = os.environ.get("CL08_MODEL_SIZE", "medium")
PROFILE = PROFILES[MODEL_SIZE]
