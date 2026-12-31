"""Compare paired replay runs to the Windows reference, including per-seed claims."""
import json
from itertools import product
from pathlib import Path


def compare(reference, repeat):
    invariants = ("model_sha256", "cache_sha256", "source_report_sha256", "source", "orders",
                  "rank", "reservoir_capacity", "extra_update_period", "generator", "replay_sources")
    for key in invariants:
        if reference[key] != repeat[key]:
            raise ValueError(f"Input mismatch: {key}")
    arms = ("repeat-current", "real-replay", "synthetic-replay")
    keys = set(product(("original", "reordered"), (0, 1), arms))
    cases = []
    for report in (reference, repeat):
        rows = {(r["order"], r["seed"], r["arm"]): r for r in report["cases"]}
        if set(rows) != keys or len(report["cases"]) != len(keys):
            raise ValueError("Incorrect run matrix")
        for row in rows.values():
            if (row["current_updates"], row["extra_updates"], row["total_updates"],
                row["target_tokens"], row["trainable_parameters"]) != (320, 40, 360, 1440, 615372):
                raise ValueError("Mismatched update or parameter budget")
        cases.append(rows)
    windows, linux = cases
    comparisons = []
    for order, seed in product(("original", "reordered"), (0, 1)):
        matched = []
        for rows in cases:
            base, real, synth = (rows[order, seed, arm] for arm in arms)
            matched.append({
                "german_before_return_synthetic_minus_control": synth["retention"]["german"]["before_return_nll"]
                    - base["retention"]["german"]["before_return_nll"],
                "control_best_final_nll": base["final_nll"] < min(real["final_nll"], synth["final_nll"]),
            })
        comparisons.append({"order": order, "seed": seed, "windows": matched[0], "cuda": matched[1]})
    return {
        "case_count": len(keys), "paired_input_and_budget_check": True,
        "synthetic_token_hash_match": {seed: v["generated_sha256"] == repeat["preparation"][seed]["generated_sha256"]
                                       for seed, v in reference["preparation"].items()},
        "max_final_nll_difference": max(abs(windows[k]["final_nll"]-linux[k]["final_nll"]) for k in keys),
        "comparisons": comparisons,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "repeat", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = compare(json.loads(args.reference.read_bytes()), json.loads(args.repeat.read_bytes()))
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result))
