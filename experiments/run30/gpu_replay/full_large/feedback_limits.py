"""Resource admission and remaining time for a feedback matrix."""


def pinned_deadline(protocol, requested, now=None):
    start = protocol["start_epoch"]
    deadline = protocol["deadline_epoch"]
    if not start < deadline <= start + 12 * 3600:
        raise ValueError("Invalid twelve-hour budget in feedback protocol")
    deadline = min(requested, deadline)
    if now is not None and deadline - now <= 10:
        raise RuntimeError("The original feedback budget has expired")
    return deadline


def check_start(cards):
    if any(card["temp"] >= 80 for card in cards):
        raise RuntimeError("Participating GPU is at or above the cooldown threshold")


def remaining_forecast(out, forecast):
    total = forecast["with_margin"]
    # Preserve the fixed startup/cooling allowance and budget a full export time
    # to read and checksum each candidate final again before it is skipped.
    completed = sum(
        (case / "result.json").is_file() and (case / "final/model.safetensors").is_file()
        for case in (out / f"{order}-s{seed}-{arm}" for seed in (0, 1)
                     for order in ("original", "reordered") for arm in ("real", "fixed", "rolling"))
    )
    return 600 + (total - 600) * (12 - completed) / 12 + completed * forecast["export_s"]
