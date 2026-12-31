"""Summarize all GPU replay arms, their paired domain losses and end-to-end cost."""
import hashlib
import json
import statistics
import sys
from pathlib import Path

DOMAINS=("code","german","pubmed","dutch","french","web","c4","pile")
ARMS=("repeat-current","real-replay","synthetic-replay")
avg=statistics.mean

def build(out):
    read=lambda f:json.loads(f.read_bytes())
    baseline=read(out/"baseline.json")["nll"]
    cases=[read(p) for p in sorted(out.glob("*-s[01]-*/result.json"))]
    keys={(r["seed"],r["order"],r["arm"]) for r in cases}
    expected={(s,o,a) for s in [0,1] for o in ("original","reordered") for a in ARMS}
    if keys!=expected or len(cases)!=12:raise ValueError(f"Incomplete matrix: {keys}")
    final={}; stats={}; timings={}; paired=[]
    for c in cases:
        assert c["base"]==baseline and c["updates"]==40
        f=c["phases"][-1]["nll"]
        fn=f'{c["order"]}-s{c["seed"]}-{c["arm"]}'
        model_file=out/fn/"final/adapter_model.safetensors"
        assert hashlib.sha256(model_file.read_bytes()).hexdigest()==c["export"]["adapter_sha256"]
        assert c["export"]["max_reload_delta"]<=1e-5
        assert (out/fn/"final/provenance.json").is_file()
        final[fn]={}
        for d in DOMAINS:
            phases=c["phases"]
            hits=[i for i,p in enumerate(phases) if p["domain"]==d]
            first=phases[hits[0]]["nll"][d] if hits else None
            before=phases[hits[1]-1]["nll"][d] if len(hits)>1 else None
            final[fn][d]=dict(base=baseline[d],final=f[d],final_minus_base=f[d]-baseline[d],
                after_first=first,before_return=before,
                before_return_minus_base=before-baseline[d] if before is not None else None,
                before_return_minus_after_first=before-first if before is not None else None,
                final_minus_after_first=f[d]-first if first is not None else None)
    for arm in ARMS:
        subset=[r for r in cases if r["arm"]==arm]
        entries=[v for k,v in final.items() if k.endswith(arm)]
        stats[arm]={d:{k:avg(row[d][k] for row in entries) if entries[0][d][k] is not None else None
                        for k in entries[0][d]} for d in DOMAINS}
        timings[arm]={k:avg(c["timing_seconds"][k] for c in subset) for k in subset[0]["timing_seconds"]}
        timings[arm].update({k:avg(c[k] for c in subset) for k in ("training_plus_generation","wall_seconds")})
    for s in [0,1]:
        for order in ("original","reordered"):
            controls=final[f"{order}-s{s}-repeat-current"]
            syn=final[f"{order}-s{s}-synthetic-replay"]
            paired.append(dict(seed=s,order=order,synthetic_minus_control_before_return={
                d:syn[d]["before_return"]-controls[d]["before_return"] for d in ("code","german")}))
    status={k:read(out/f"{k}-status.json") for k in ("calibrate","matrix")}
    if any(s["reason"]!="completed" or s["code"]!=0 for s in status.values()):raise ValueError("Guard did not report successful completion")
    old=[]
    for f in sorted(out.glob("attempt-*-interrupted/matrix-status.json")):
        previous=read(f)
        transition=f.parent/"transition.json"
        if transition.exists():
            previous["reason"]=read(transition)["reason"]
        old.append(previous)
    attempts=old+[status["matrix"]]
    assert len(list(out.rglob("*.safetensors")))==len(cases)
    curves={f'{r["order"]}-s{r["seed"]}-{r["arm"]}':[
        dict(phase=phase["phase"],active_domain=phase["domain"],nll=phase["nll"],
             final_minus_base_at_phase=phase["delta_base"]) for phase in r["phases"]] for r in cases}
    return dict(baseline=baseline,domains_by_arm=stats,individual=final,paired=paired,phase_nll=curves,
        time_mean_per_run_seconds=timings,
        matrix_wall_seconds=status["matrix"]["end"]-attempts[0]["start"],
        attempt_wall_seconds=[a["end"]-a["start"] for a in attempts],
        reasons=[a["reason"] for a in attempts],
        cooling_pauses=sum(a.get("cooling_pauses",0) for a in attempts),
        cooling_seconds=sum(a.get("cooling_seconds",0) for a in attempts),
        inclusive_from_initial_preflight_seconds=status["matrix"]["end"]-(status["matrix"]["deadline"]-43200),
        matrix_peaks={k:max(a["peaks"][k] for a in attempts) for k in attempts[0]["peaks"]},calibration_peaks=status["calibrate"]["peaks"],
        exports=[dict(case=f'{r["order"]}-s{r["seed"]}-{r["arm"]}',**r["export"]) for r in cases])

if __name__=="__main__":
    out=Path(sys.argv[1]); results=build(out)
    dest=out/"report.json"
    dest.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:results[k] for k in ("baseline","time_mean_per_run_seconds","matrix_wall_seconds","matrix_peaks")},indent=2))
