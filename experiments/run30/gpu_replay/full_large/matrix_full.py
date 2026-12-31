import gc
import json
import shutil
import statistics
import tempfile
import time
from pathlib import Path
import torch

from full_large import BASE,CACHE_SHA,KW,OUT,REPO,WEIGHT_SHA,AutoModelForCausalLM,AutoTokenizer,dump,eval_rows,init,model_at,optimizer,sha,stamped,synth,train_step
import sys
sys.path.insert(0,str(REPO/"experiments/run30/gpu_replay"))
from dataset import DOMAINS,ORDERS,grams
from experiment import ARMS,average,sources,stream

MEDIUM=Path("/medium-run")

def selection(data):
    plan=json.loads((MEDIUM/"selection.json").read_bytes())
    assert plan["cache_sha256"]==CACHE_SHA
    info={**plan,"model_sha256":WEIGHT_SHA,"medium_selection_sha256":sha(MEDIUM/"selection.json")}
    dump("selection.json",info)
    valid={d:data["val"][d][plan["validation"][d]].long() for d in DOMAINS}
    assert all(v.shape==(24,257) for v in valid.values())
    return plan,valid

def sweep(model,valid):
    return {d:eval_rows(model,rows) for d,rows in valid.items()}

def export(model,stage,probe):
    reference=eval_rows(model,probe)
    state={n:p.detach().cpu() for n,p in model.named_parameters()}
    state["lm_head.weight"]=state["transformer.wte.weight"]
    model.save_pretrained(stage,state_dict=state,safe_serialization=True)
    del state
    AutoTokenizer.from_pretrained(BASE,local_files_only=True).save_pretrained(stage)
    gc.collect()
    restored=AutoModelForCausalLM.from_pretrained(stage,**KW).eval()
    assert restored.lm_head.weight is restored.transformer.wte.weight
    actual=eval_rows(restored,probe)
    delta=max(abs(x-y) for x,y in zip(actual,reference))
    if delta>1e-4: raise ValueError(f"CPU reload discrepancy {delta}")
    del restored
    info=dict(model_sha256=sha(stage/"model.safetensors"),probe_nll=reference,cpu_reload_nll=actual,max_reload_delta=delta)
    (stage/"provenance.json").write_text(json.dumps(info,indent=2))
    return info

def preflight(data):
    plan,valid=selection(data)
    m,load_time=stamped(model_at)
    per,secs=stamped(sweep,m,valid)
    dump("baseline.json",dict(nll=average(per),per_window=per,validation=plan["validation"],seconds=secs,model_sha256=WEIGHT_SHA))
    rows,_=stream(data,plan,0,"original")
    opt=optimizer(m,False)
    train_step(m,opt,torch.cat([rows[:8],rows[7:8]]),check=True)
    with tempfile.TemporaryDirectory(dir=OUT,prefix="calibration-") as tmp:
        _,exp=stamped(export,m,Path(tmp),valid["code"][:2])
    b=json.loads((OUT/"cl08-bench.json").read_bytes())
    estimate=12*(load_time+5*secs+40*max(b["text_step_s"])+exp)+4*40*b["gen_1_s"]
    dump("matrix-forecast.json",dict(seconds=estimate,with_margin=estimate*1.6+600,baseline_s=secs,load_s=load_time,export_verify_s=exp))
    print("Validated baseline, full checkpoint restore, and matrix forecast",estimate,flush=True)

def case(data,plan,valid,validation_grams,base,seed,order,arm):
    name=f"{order}-s{seed}-{arm}"
    path=OUT/name
    reference=None
    if path.exists():
        r=json.loads((path/"result.json").read_bytes())
        assert r["updates"]==40 and r["export"]["model_sha256"]==sha(path/"final/model.safetensors")
        if r.get("layout")=="model-gpu3-adam-gpu0" or name!="original-s0-repeat-current": return
        audit=OUT/"control-layout-parity.json"
        if audit.is_file():
            saved=json.loads(audit.read_bytes())
            assert saved["window_scores"]==960 and saved["max_abs_delta"]<=1e-4
            return
        reference=r
    else:
        path.mkdir()
    t=time.monotonic()
    model,load_s=stamped(model_at)
    opt=optimizer(model,False)
    rows,labels=stream(data,plan,seed,order)
    teacher=None
    if arm=="synthetic-replay":
        teacher,t_load=stamped(lambda:AutoModelForCausalLM.from_pretrained(BASE,device_map={"":2},**KW).eval().requires_grad_(False))
        load_s+=t_load
    steps=[];generations=[];evals=[];phases=[];trace=[]
    selected=sources(len(rows),seed)
    for phase,domain in enumerate(labels):
        values=[]
        for pos in range(phase*64,(phase+1)*64,8):
            i=pos+7
            src=i if arm=="repeat-current" else selected[i]
            extra=rows[src]
            if teacher is not None:
                generated,secs=stamped(synth,teacher,extra[:16][None],49,4000+seed*100000+src,40)
                extra=generated[0];generations.append(secs)
                assert torch.equal(extra[:16],rows[src,:16]) and validation_grams.isdisjoint(grams(extra))
            value,secs=stamped(train_step,model,opt,torch.cat([rows[pos:pos+8],extra[None]]),None,len(steps)==0)
            values.append(value);steps.append(secs);trace.append(src)
        per,secs=stamped(sweep,model,valid)
        evals.append(secs);metrics=average(per)
        phases.append(dict(phase=phase+1,domain=domain,nll=metrics,per_window=per,delta_base={d:metrics[d]-base[d] for d in DOMAINS},step_losses=values))
        if reference is None: dump(name+"/phases.json",phases)
        print(name,"phase",phase+1,flush=True)
    del teacher,opt
    if reference is not None:
        diffs=[abs(x-y) for new,old in zip(phases,reference["phases"]) for d in valid for x,y in zip(new["per_window"][d],old["per_window"][d])]
        error=max(diffs)
        dump("control-layout-parity.json",dict(window_scores=len(diffs),max_abs_delta=error,wall_seconds=time.monotonic()-t,steps=steps,evaluations=evals))
        if error>1e-4: raise ValueError(f"Different hardware layouts disagree: {error}")
        print("verified all paired control phases",error,flush=True)
        return
    stage=path/"export.pending"
    verified,exp=stamped(export,model,stage,valid["code"][:2])
    stage.rename(path/"final")
    record=dict(layout="model-gpu3-adam-gpu0" if (OUT/"optimizer-layout.json").exists() else "sharded",seed=seed,order=order,arm=arm,phases=phases,base=base,replay_sources=trace,updates=len(steps),trained_target_tokens=40*9*64,
                step_seconds=steps,generation_seconds=generations,export=verified,wall_seconds=time.monotonic()-t,
                timing_seconds=dict(load=load_s,training=sum(steps),generation=sum(generations),evaluation=sum(evals),export_verify=exp))
    dump(name+"/result.json",record)
    print("completed",name,record["wall_seconds"],flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()

def matrix(data):
    plan,valid=selection(data)
    base=json.loads((OUT/"baseline.json").read_bytes())["nll"]
    grams_valid=set().union(*(set(grams(x)) for rows in valid.values() for x in rows))
    for seed in [0,1]:
        for order in ORDERS:
            for arm in ARMS:
                case(data,plan,valid,grams_valid,base,seed,order,arm)
    print("12 finished",flush=True)
