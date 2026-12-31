"""Audit paired row selection, per-phase metrics, student sizes and full exports."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

def read(path):
    return json.loads(path.read_bytes())

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(4<<20),b""): h.update(chunk)
    return h.hexdigest()

def validate(out,medium,check_weights):
    selection=read(out/"selection.json")
    original=read(medium/"selection.json")
    assert all(selection[k]==original[k] for k in ("train","validation","cache_sha256","source_sha256"))
    results=[]
    for seed in (0,1):
        for order in ("original","reordered"):
            for arm in ("repeat-current","real-replay","synthetic-replay"):
                name=f"{order}-s{seed}-{arm}"
                case=out/name
                r=read(case/"result.json")
                ref=read(medium/name/"result.json")
                assert r["layout"]=="model-gpu3-adam-gpu0" and r["updates"]==40 and r["trained_target_tokens"]==23040
                assert r["replay_sources"]==[x["source"] for x in ref["replay"]]
                assert [p["domain"] for p in r["phases"]]==[p["domain"] for p in ref["phases"]]
                assert len(r["generation_seconds"])==(40 if arm=="synthetic-replay" else 0)
                assert all(len(p["step_losses"])==8 and sum(map(len,p["per_window"].values()))==192 for p in r["phases"])
                assert r["export"]["max_reload_delta"]<=1e-4
                assert len(list(case.glob("final/model*.safetensors")))==1 and not (case/"export.pending").exists()
                weights=case/"final/model.safetensors"
                with weights.open("rb") as f:
                    length=struct.unpack("<Q",f.read(8))[0]
                    header=json.loads(f.read(length))
                tensors={k:v for k,v in header.items() if k!="__metadata__"}
                assert len(tensors)==436 and all(t["dtype"]=="F32" for t in tensors.values())
                elements=sum((t["data_offsets"][1]-t["data_offsets"][0])//4 for t in tensors.values())
                assert elements==774030080
                if check_weights: assert digest(weights)==r["export"]["model_sha256"]
                results.append(dict(case=name,parameters=elements,bytes=weights.stat().st_size,sha256=r["export"]["model_sha256"],restore_delta=r["export"]["max_reload_delta"]))
    assert len(results)==12
    return dict(cases=results,compared_to_medium_selection=True,paired_source_indices=480,full_weight_sha_verified=check_weights)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path);p.add_argument("medium",type=Path)
    p.add_argument("--hash",action="store_true")
    args=p.parse_args()
    audit=validate(args.out,args.medium,args.hash)
    (args.out/"verification.json").write_text(json.dumps(audit,indent=2))
    print("Validated",len(audit["cases"]),"cases",flush=True)
