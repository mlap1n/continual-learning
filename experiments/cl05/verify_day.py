"""Check committed day budgets and the newly published records from all live cases."""

from collections import Counter
import json
import math
from pathlib import Path
import sys

from status import status


def inspect(root):
    overview = status(root)
    checks = []
    for case in overview["runs"]:
        if case["state"] == "queued":
            continue
        folder = root / case["arm"] / f"seed-{case['seed']}"
        attempt = folder / f"attempt-{case['attempt']}"
        report_path = attempt / "output/report.json"
        if not report_path.is_file():
            continue
        report = json.loads(report_path.read_text())
        days = report["days"]
        number = days[-1]["day"] if days else 0
        expected = (114, 0) if case["arm"] == "finetune_nodream" else (114, 274)
        for i, day in enumerate(days, 1):
            assert day["day"] == i, (attempt, day["day"], i)
            assert (day["text_steps"], day["dream_steps"]) == expected, (attempt, i)
            assert sum(pool["count"] for pool in day["pools"]) == (2048 if expected[1] else 0), (attempt, i)
            assert all(math.isfinite(v) for v in day["held_out_ce_nats"].values()), (attempt, i)
        counts = Counter()
        totals = Counter()
        ratios = Counter()
        records = Counter()
        telemetry = attempt / "output/telemetry-rank0.jsonl"
        if telemetry.is_file():
            with telemetry.open() as stream:
                for line in stream:
                    if not line.endswith("\n"):
                        break
                    event = json.loads(line)
                    kind = event["kind"]
                    loss = event["loss"]
                    assert math.isfinite(loss) and loss > 0, (attempt, event)
                    if counts[kind] >= 20:
                        ratio = loss / (totals[kind] / counts[kind])
                        ratios[kind] = max(ratios[kind], ratio)
                    if event["day"] <= number:
                        records[kind] += 1
                    counts[kind] += 1
                    totals[kind] += loss
            measured_days = number - report["resumed_from_day"]
            assert (records["text"], records["dream"]) == tuple(measured_days * count for count in expected)
        checks.append({
            "arm": case["arm"], "seed": case["seed"], "days": number, "steps_checked": sum(counts.values()),
            "max_loss_over_prior_mean_by_kind": dict(ratios), "last_day_phase_min": case.get("last_day_phase_min"),
            "published_checkpoints": sorted(p.name for p in (attempt / "output/checkpoints").glob("day-*")),
            "day1_pool_sha256": [pool["sha256"] for pool in days[0]["pools"]] if days else [],
            "anchor_kl_day1": days[0]["anchor_kl"] if days else None,
        })
    return {"ts": overview["timestamp"], "cases": checks}


if __name__ == "__main__":
    print(json.dumps(inspect(Path(sys.argv[1])), allow_nan=False))
