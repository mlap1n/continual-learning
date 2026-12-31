"""Audit final files and summarize the preregistered feedback contrast."""
import argparse
import hashlib
import json
import math
import statistics
import struct
from pathlib import Path

ARMS = ("real", "fixed", "rolling")
EXTERNAL = ("dutch", "french", "web", "c4", "pile")
ORDERS = ("original", "reordered")
mean = statistics.mean


def read(path):
    return json.loads(path.read_bytes())


def assess_gap(gap):
    if len(gap) != 5 or not all(map(math.isfinite,gap)):
        raise ValueError("Expected five finite paired gaps")
    slope = sum((i-2)*v for i,v in enumerate(gap))/10
    return dict(by_phase=gap,slope=slope,positive_final_and_slope=gap[-1]>0 and slope>0,
                strictly_increasing=all(b>a for a,b in zip(gap,gap[1:])))


def verify_paired_generation(fixed, rolling, parity):
    if (not parity["student_probes_identical"] or parity["max_metric_error"] > 1e-5
            or parity["generated_windows"] != len(fixed[0]["generated"])
            or fixed[0]["generated"] != rolling[0]["generated"]):
        raise ValueError("Phase one differs between the paired students")
    left, right = fixed[0], rolling[0]
    if left["end_signature"] != right["end_signature"] or left["source_ids"] != right["source_ids"]:
        raise ValueError("Phase-one model or replay source mismatch")
    series = [(left["step_losses"], right["step_losses"])]
    for key in ("per_window", "kl_per_window"):
        series.extend((values, right[key][d]) for d, values in left[key].items())
    if any(len(a) != len(b) or any(abs(x - y) > 1e-5 for x, y in zip(a, b)) for a, b in series):
        raise ValueError("Phase-one raw measurements differ")
    return [sum(x != y for x, y in zip(a["generated"], b["generated"]))
            for a, b in zip(fixed, rolling)]


def audit_weights(path, expected):
    digest=hashlib.sha256()
    with path.open("rb") as f:
        header_len=f.read(8)
        header=f.read(struct.unpack("<Q",header_len)[0])
        tensors=json.loads(header)
        tensors.pop("__metadata__",None)
        assert len(tensors)==436 and all(t["dtype"]=="F32" for t in tensors.values())
        assert sum(math.prod(t["shape"]) for t in tensors.values())==774030080
        digest.update(header_len)
        digest.update(header)
        for block in iter(lambda:f.read(4<<20),b""): digest.update(block)
    if digest.hexdigest()!=expected: raise ValueError(f"Different weights at {path}")


def summarize(out, parent):
    protocol=read(out/"protocol.json")
    digest=hashlib.sha256((out/"protocol.json").read_bytes()).hexdigest()
    baseline=read(out/"baseline.json")["nll"]
    selection=read(out/"selection.json")
    old_selection=read(parent/"selection.json")
    assert selection==old_selection and protocol["lr"]==3e-5
    status=read(out/"matrix-status.json")
    assert status["code"]==0 and status["reason"]=="completed" and status["node_ceiling"]==.85
    cases={}; paired=[]; initial=set(); hashes={}
    for seed in (0,1):
        for order in ORDERS:
            prefix=f"{order}-s{seed}-"
            ref=read(parent/(prefix+"real-replay")/"result.json")
            for arm in ARMS:
                name=prefix+arm
                r=read(out/name/"result.json")
                assert r["protocol_sha256"]==digest and (r["seed"],r["order"],r["arm"])==(seed,order,arm)
                assert r["updates"]==40 and r["trained_target_tokens"]==23040 and len(r["phases"])==5
                assert len(r["generation_seconds"])==(0 if arm=="real" else 40)
                assert r["base"]==baseline
                assert [v for p in r["phases"] for v in p["source_ids"]]==ref["replay_sources"]
                assert [p["domain"] for p in r["phases"]]==[p["domain"] for p in ref["phases"]]
                initial.add(r["initial_signature"])
                for i,p in enumerate(r["phases"]):
                    assert len(p["step_losses"])==len(p["source_ids"])==8
                    assert len(p["generated"])==(0 if arm=="real" else 8)
                    assert all(len(row)==65 for row in p["generated"])
                    assert set(p["nll"])==set(p["kl"])==set(baseline)
                    for d in baseline:
                        for k in ("per_window","kl_per_window"):
                            assert len(p[k][d])==24 and all(map(math.isfinite,p[k][d]))
                        assert math.isclose(mean(p["per_window"][d]),p["nll"][d],abs_tol=1e-10)
                        assert math.isclose(mean(p["kl_per_window"][d]),p["kl"][d],abs_tol=1e-10)
                    expected=None if arm=="real" else r["initial_signature"]
                    if arm=="rolling" and i>0: expected=r["phases"][i-1]["end_signature"]
                    assert p["teacher_signature"]==expected
                assert r["export"]["max_reload_delta"]<=1e-4
                hashes[name]=r["export"]["model_sha256"]
                audit_weights(out/name/"final/model.safetensors",hashes[name])
                cases[name]=r
            parity=read(out/(prefix+"rolling")/"phase-one-parity.json")
            fixed=cases[prefix+"fixed"]["phases"]; rolling=cases[prefix+"rolling"]["phases"]
            assert parity["generated_windows"]==8 and parity["max_metric_error"]<=1e-5
            generated_differences=verify_paired_generation(fixed,rolling,parity)
            gap=[mean(b["nll"][d]-a["nll"][d] for d in EXTERNAL) for a,b in zip(fixed,rolling)]
            paired.append(dict(seed=seed,order=order,parity=parity,changed_windows=generated_differences,**assess_gap(gap)))
    assert len(initial)==1 and len(cases)==12
    macro={}; all_domains={}; timing={}
    for arm in ARMS:
        sel=[r for r in cases.values() if r["arm"]==arm]
        macro[arm]=[]
        for i in range(5):
            ps=[r["phases"][i] for r in sel]
            macro[arm].append(dict(external_delta=mean(p["delta_base"][d] for p in ps for d in EXTERNAL),
                external_nll=mean(p["nll"][d] for p in ps for d in EXTERNAL),
                external_kl=mean(p["kl"][d] for p in ps for d in EXTERNAL),
                current_gain=mean(p["current_domain_gain"] for p in ps)))
        all_domains[arm]={d:dict(final_delta=mean(r["phases"][-1]["delta_base"][d] for r in sel),
                                  final_kl=mean(r["phases"][-1]["kl"][d] for r in sel)) for d in baseline}
        timing[arm]={k:mean(r["timing_seconds"][k] for r in sel) for k in sel[0]["timing_seconds"]}
        timing[arm]["wall"]=mean(r["wall_seconds"] for r in sel)
    telemetry=[json.loads(line) for line in (out/"matrix-telemetry.jsonl").read_text().splitlines()]
    peaks={k:max(s[k] for s in telemetry) for k in ("cpu","ram","gpu_busy","gpu_power")}
    peaks["temp"]=max(c["temp"] for s in telemetry for c in s["cards"])
    peaks["vram_mib"]=max(c["vram_mib"] for s in telemetry for c in s["cards"])
    return dict(paired=paired,criterion_pairs=sum(p["positive_final_and_slope"] for p in paired),
        mean_gap=[mean(p["by_phase"][i] for p in paired) for i in range(5)],
        baseline=baseline,macro=macro,domains=all_domains,time=timing,sha256=hashes,peak=peaks,
        verified_cases=len(cases),total_updates=480,generated_windows=320,restored_nll_error=max(r["export"]["max_reload_delta"] for r in cases.values()),
        matrix_s=status["end"]-status["start"],inclusive_s=status["end"]-protocol["start_epoch"],cooling_s=status["cooling"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("prior_matrix",type=Path)
    args=parser.parse_args()
    result=summarize(args.out,args.prior_matrix)
    path=args.out/"feedback-report.json"
    stage=path.with_suffix(".tmp")
    stage.write_text(json.dumps(result,indent=2,allow_nan=False))
    stage.replace(path)
    print("verified",result["verified_cases"],"paired criterion",result["criterion_pairs"],flush=True)
