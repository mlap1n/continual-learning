"""Pair the two seed-0 repeat-current experiments on their identical held-out windows."""
import json
import sys
from pathlib import Path


def load(path):
    return json.loads(path.read_bytes())


def read_run(root):
    case = root / "original-s0-repeat-current"
    result = load(case / "result.json")
    baseline = load(root / "baseline.json")
    plan = load(root / "selection.json")
    assert result["order"] == "original" and result["seed"] == 0
    assert result["arm"] == "repeat-current" and result["base"] == baseline["nll"]
    assert result["updates"] == 40 and result["trained_target_tokens"] == 23040
    assert [p["domain"] for p in result["phases"]] == ["code", "german", "code", "pubmed", "german"]
    return result, baseline, plan


def compare(medium, xl):
    m, mb, mp = read_run(medium)
    x, xb, xp = read_run(xl)
    assert mp["train"] == xp["train"] and mp["validation"] == xp["validation"]
    assert mb["validation"] == xb["validation"] and m["replay"] == x["replay"]
    assert mb["model_sha256"] != xb["model_sha256"] and mb["cache_sha256"] == xb["cache_sha256"]
    domains = {}
    retention = {}
    for d, xm in xb["nll"].items():
        mm = mb["nll"][d]
        xf, mf = x["phases"][-1]["nll"][d], m["phases"][-1]["nll"][d]
        domains[d] = dict(medium_base=mm, xl_base=xm, base_xl_minus_medium=xm-mm,
                          medium_final=mf, xl_final=xf, final_xl_minus_medium=xf-mf,
                          medium_change=mf-mm, xl_change=xf-xm,
                          adaptation_difference=(xf-xm)-(mf-mm))
        occurrences = [i for i,p in enumerate(x["phases"]) if p["domain"] == d]
        if occurrences:
            i = occurrences[0]
            retention[d] = {}
            for name, run in [("xl", x), ("medium", m)]:
                phases = run["phases"]
                after = phases[i]["nll"][d]
                before = phases[occurrences[1]-1]["nll"][d] if len(occurrences)>1 else None
                retention[d][name] = dict(after_first=after, before_return=before,
                                          before_return_minus_after_first=None if before is None else before-after,
                                          final_minus_after_first=phases[-1]["nll"][d]-after)
    return dict(domains=domains,retention=retention,seed=0,order="original",
                optimizer_steps=40,training_tokens=23040,
                medium_wall_seconds=m["wall_seconds"],xl_wall_seconds=x["wall_seconds"],
                medium_timing_seconds=m["timing_seconds"],xl_timing_seconds=x["timing_seconds"],
                xl_adapter_sha256=x["export"]["adapter_sha256"],xl_model_sha256=xb["model_sha256"],
                xl_gpu=load(xl/"control-status.json")["peaks"])


if __name__ == "__main__":
    medium, xl = map(Path, sys.argv[1:])
    result = compare(medium, xl)
    (xl/"size-comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
