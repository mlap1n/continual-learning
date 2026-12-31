"""Verify matched runs and report forgetting, adaptation and routing costs."""
import argparse
import json
from pathlib import Path
from statistics import mean

DOMAINS = ("code", "german", "dutch", "pubmed", "french")
SETTINGS = Path(__file__).resolve().parents[3] / (
    "data/continual/reference-run30-windows-20261130/run30_gpt2medium/settings30.json"
)


def read(path):
    return json.loads(path.read_bytes())


def metrics(single, fixed):
    return dict(single=single["routed_suffix"], fixed_known=fixed["oracle_suffix"], fixed_routed=fixed["routed_suffix"])


def differences(after, before):
    return {key: after[key]-before[key] for key in after}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    control, pool = (read(args.run/arm/"records.json") for arm in ("single","fixed"))
    c, p = ({row["day"]: row for row in rows} for rows in (control, pool))
    if list(c) != list(p) or len(c) <= 1:
        raise ValueError("Both arms must have the same completed days")
    daily = []
    for day in list(c)[1:]:
        a, b = c[day], p[day]
        for key in ("inputs_sha256","fit_sha256","text_steps","dream_steps","routed_domains"):
            if a[key] != b[key]:
                raise ValueError(f"Mismatched {key} at day {day}")
        for key in ("text_by_adapter", "dream_windows_by_adapter", "dream_steps_by_adapter"):
            if sum(a[key]) != sum(b[key]):
                raise ValueError(f"Mismatched {key} budget at day {day}")
        sets = {}
        for domain, m in b["sets"].items():
            sets[domain] = dict(
                routed_ce_minus_single=m["routed_ce"]-a["sets"][domain]["routed_ce"],
                regret_suffix=m["routed_suffix"]-m["best_suffix"],
                route_counts=m["route_counts"])
            if "oracle_suffix" in m:
                sets[domain]["routed_minus_known_suffix"] = m["routed_suffix"]-m["oracle_suffix"]
            if "route_accuracy" in m:
                sets[domain]["route_accuracy"] = m["route_accuracy"]
        daily.append(dict(day=day, sets=sets, single_kl=a["kl_to_initial"], fixed_kl=b["kl_to_initial"],
                          single_wall_s=a["wall_s"], fixed_wall_s=b["wall_s"]))

    smoke = read(args.run/"launch.json")["identity"]["smoke"]
    episodes = []
    if not smoke:
        schedule = read(SETTINGS)["A"]["schedule_of"]
        for domain in DOMAINS:
            seen = [i for i in list(c)[1:] if domain in ({schedule[i]} if isinstance(schedule[i],str) else schedule[i])]
            blocks = []
            for day in seen:
                if blocks and day == blocks[-1][-1]+1:
                    blocks[-1].append(day)
                else:
                    blocks.append([day])
            for i, block in enumerate(blocks):
                before, end = block[0]-1, block[-1]
                row = dict(domain=domain, start=block[0], end=end,
                           adaptation=differences(metrics(c[end]["sets"][domain],p[end]["sets"][domain]),
                                                  metrics(c[before]["sets"][domain],p[before]["sets"][domain])))
                if i:
                    last = blocks[i-1][-1]
                    row["forgetting"] = differences(metrics(c[before]["sets"][domain],p[before]["sets"][domain]),
                                                   metrics(c[last]["sets"][domain],p[last]["sets"][domain]))
                episodes.append(row)
    forgetting = [x["forgetting"] for x in episodes if "forgetting" in x]
    report = dict(smoke=smoke, complete=all((args.run/arm/"complete.json").is_file() for arm in ("single","fixed")),
                  final_day=next(reversed(c)), daily=daily, episodes=episodes)
    if forgetting:
        report["mean_forgetting_suffix"] = {key: mean(x[key] for x in forgetting) for key in forgetting[0]}
    out = args.run/"comparison.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    tmp.replace(out)
    print(f"Verified {len(daily)} paired days; report: {out}")


if __name__ == "__main__":
    main()
