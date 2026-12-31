import argparse
import json
import statistics
from pathlib import Path

def read(p):
    return json.loads(p.read_bytes())

def build(out, medium):
    base=read(out/"baseline.json")["nll"]
    baseline_medium=read(medium/"baseline.json")["nll"]
    cases=sorted(out.glob("*-s[01]-*/result.json"))
    expected={f"{order}-s{seed}-{arm}" for seed in (0,1) for order in ("original","reordered") for arm in ("repeat-current","real-replay","synthetic-replay")}
    if {p.parent.name for p in cases}!=expected: raise ValueError("Incomplete matrix")
    records={p.parent.name:read(p) for p in cases}
    matched={p.parent.name:read(medium/p.parent.name/"result.json") for p in cases}
    summary={};by_domain={};paired=[]
    for arm in ("repeat-current","real-replay","synthetic-replay"):
        names=[k for k in records if k.endswith(arm)]
        selected=[records[k] for k in names]
        assert all(r["updates"]==40 and len(r["phases"])==5 and len(r["step_seconds"])==40 and r["export"]["max_reload_delta"]<=1e-4 for r in selected)
        summary[arm]={k:statistics.mean(r["timing_seconds"][k] for r in selected) for k in selected[0]["timing_seconds"]}
        summary[arm]["wall"]=statistics.mean(r["wall_seconds"] for r in selected)
        summary[arm]["mean_step"]=summary[arm]["training"]/40
        by_domain[arm]={}
        for d in base:
            final=[records[n]["phases"][-1]["nll"][d] for n in names]
            mid=[matched[n]["phases"][-1]["nll"][d] for n in names]
            by_domain[arm][d]={"large_final_delta":statistics.mean(final)-base[d],"medium_final_delta":statistics.mean(mid)-baseline_medium[d],"large_final":statistics.mean(final)}
            if d in ("code","german"):
                retention=[]
                for name in names:
                    phases=records[name]["phases"]
                    hits=[i for i,p in enumerate(phases) if p["domain"]==d]
                    retention.append(phases[hits[1]-1]["nll"][d]-phases[hits[0]]["nll"][d])
                by_domain[arm][d]["mean_before_return_minus_after_first"]=statistics.mean(retention)
                by_domain[arm][d]["n_worse_before_return"]=sum(x>0 for x in retention)
    for seed in (0,1):
        for order in ("original","reordered"):
            for arm in ("real-replay","synthetic-replay"):
                name=f"{order}-s{seed}-"
                control=records[name+"repeat-current"];r=records[name+arm]
                diffs={}
                for d in ("code","german"):
                    hits=[i for i,p in enumerate(r["phases"]) if p["domain"]==d]
                    t=hits[1]-1
                    diffs[d]=r["phases"][t]["nll"][d]-control["phases"][t]["nll"][d]
                paired.append(dict(seed=seed,order=order,arm=arm,before_return_difference_from_control=diffs))
    return dict(base=base,medium_base=baseline_medium,mean_timings_s=summary,domains=by_domain,paired=paired,total_updates=sum(r["updates"] for r in records.values()),worst_reload_delta=max(r["export"]["max_reload_delta"] for r in records.values()))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path);p.add_argument("medium",type=Path)
    a=p.parse_args()
    (a.out/"report.json").write_text(json.dumps(build(a.out,a.medium),indent=2))
