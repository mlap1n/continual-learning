"""Compile a Dreaming Transformers day into deterministic training events."""

from dataclasses import dataclass
import hashlib
import json
import math
import random


ARMS = {
    "finetune_nodream": ("night", False, False),
    "finetune_free": ("night", True, False),
    "day_whole_morning_evening_dawn": ("evening", True, False),
    "day_whole_morning_evening_shuffled": ("evening", True, True),
    "day_whole_ema_2day": ("ema", True, False),
    "day_whole_ema_2day_shuffled": ("ema", True, True),
    "day_whole_morning_evening_once": ("once", True, False),
    "once_nodream": ("once", False, False),
}


@dataclass(frozen=True)
class Settings:
    day_windows: int = 640
    held_out_windows: int = 32
    batch_size: int = 16
    passes: int = 3
    repeat_gap: int = 2
    stretch_arrivals: int = 4
    pool_size: int = 2048
    held_dreams: int = 64
    block_steps: int = 160

    def __post_init__(self):
        if min(self.day_windows, self.held_out_windows, self.batch_size, self.passes,
               self.repeat_gap, self.stretch_arrivals) < 1:
            raise ValueError("window, batch, pass and arrival counts must be positive")
        train_windows = self.day_windows - self.held_out_windows
        if train_windows <= 0 or train_windows % self.batch_size:
            raise ValueError("training windows must be positive and divisible by batch size")
        if min(self.pool_size, self.held_dreams, self.block_steps) < 0:
            raise ValueError("dream counts must be nonnegative")


@dataclass(frozen=True)
class Event:
    kind: str
    phase: str
    stretch: int = 0
    arrival: int = 0
    indices: tuple[int, ...] = ()
    count: int = 0
    label: str = ""
    seed: int | None = None


@dataclass(frozen=True)
class DayPlan:
    train: tuple[int, ...]
    held_out: tuple[int, ...]
    anchor: str
    events: tuple[Event, ...]


def derive_seed(seed, day, purpose, *, stretch=0, rank=0):
    """Use a stable, arm-independent seed for one stream of randomness."""
    key = json.dumps(["dt-gpt2-rebuild-v1", seed, day, purpose, stretch, rank],
                     separators=(",", ":")).encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") & ((1 << 63) - 1)


def _batches(windows, size):
    return [tuple(windows[start:start + size]) for start in range(0, len(windows), size)]


def _shares(total, weights):
    boundaries = [round(total * count / sum(weights))
                  for count in _prefix_counts(weights)]
    return [right - left for left, right in zip([0, *boundaries], boundaries)]


def _prefix_counts(weights):
    count = 0
    for weight in weights:
        count += weight
        yield count


def _stretches(arrivals, repeats, gap, size):
    by_time = {}
    for batch in range(arrivals):
        for repeat in range(repeats):
            by_time.setdefault(batch + gap * repeat, []).append((batch, repeat))
    stretches = [[] for _ in range(math.ceil(arrivals / size))]
    for time, batches in sorted(by_time.items()):
        ordered = sorted(batches, key=lambda batch: batch[1])
        stretches[min(time // size, len(stretches) - 1)].append((time + 1, ordered))
    return stretches


def plan_day(arm, *, seed, day, settings=Settings()):
    """Use one-based arrival counts and zero-based indices within each day's windows."""
    if day < 1:
        raise ValueError("day numbering starts at one")
    mode, dreams, shuffled = ARMS[arm]
    size = settings.batch_size
    window_order = random.Random(derive_seed(seed, day, "split")).sample(
        range(settings.day_windows), settings.day_windows
    )
    held = tuple(window_order[:settings.held_out_windows])
    train = tuple(window_order[settings.held_out_windows:])
    batches = _batches(train, size)
    arrivals = len(batches)
    repeats = 1 if mode in ("night", "once") else settings.passes
    stretch_size = settings.stretch_arrivals if mode == "ema" else arrivals
    cycles = _stretches(arrivals, repeats, settings.repeat_gap, stretch_size)
    weights = [sum(len(batches) for _, batches in cycle) for cycle in cycles]
    pool_sizes = _shares(settings.pool_size, weights) if dreams else [0] * len(cycles)
    blocks = _shares(settings.block_steps, weights) if dreams else [0] * len(cycles)
    if dreams and min(pool_sizes) < size:
        raise ValueError("each dream pool must contain at least one batch")
    anchor = {"night": "bedtime", "ema": "ema"}.get(mode, "morning")
    events = [
        Event("anchor", anchor, count=settings.held_dreams,
              seed=derive_seed(seed, day, "held")),
        Event("probe", mode, label="0"),
    ]
    pool_rng = random.Random(derive_seed(seed, day, "dream-batches"))
    repeat_rng = random.Random(derive_seed(seed, day, "shuffled-repeats"))
    pass_rng = random.Random(derive_seed(seed, day, "text-passes"))

    def dream(phase, stretch, arrival):
        indices = tuple(pool_rng.sample(range(pool_sizes[stretch]), size))
        events.append(Event("dream", phase, stretch, arrival, indices))

    def text(phase, stretch, arrival, indices):
        events.append(Event("text", phase, stretch, arrival, indices))
        if dreams:
            dream(phase, stretch, arrival)

    marks = [(math.ceil(arrivals * fraction), label)
             for fraction, label in ((0.25, "0.25"), (0.5, "0.5"), (0.75, "0.75"))]
    for stretch, cycle in enumerate(cycles):
        if dreams:
            events.append(Event("pool", anchor, stretch, count=pool_sizes[stretch],
                                seed=derive_seed(seed, day, "pool", stretch=stretch)))
        if mode == "night":
            for _ in range(settings.passes):
                for batch in _batches(pass_rng.sample(train, len(train)), size):
                    text("night", stretch, arrivals, batch)
        else:
            for arrival, exposures in cycle:
                available = min(arrival, arrivals)
                for batch, repeat in exposures:
                    indices = (tuple(repeat_rng.sample(train[:available * size], size))
                               if shuffled and repeat else batches[batch])
                    text("day", stretch, available, indices)
                for at, label in marks:
                    if arrival == at:
                        events.append(Event("probe", "day", stretch, available, label=label))

        if mode == "once":
            events.append(Event("probe", "day", stretch, arrivals, label="before_evening"))
            for _ in range(settings.passes - 1):
                for batch in _batches(pass_rng.sample(train, len(train)), size):
                    text("evening", stretch, arrivals, batch)
        for _ in range(blocks[stretch]):
            dream("block", stretch, min(cycle[-1][0], arrivals))

    events.append(Event("probe", mode, len(cycles) - 1, arrivals, label="1"))
    return DayPlan(train, held, anchor, tuple(events))
