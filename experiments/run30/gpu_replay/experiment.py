"""Matched GPT-2 GPU replay experiment. Frozen backbone, trainable attention LoRA."""
import argparse
import contextlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM

from model_profiles import MODEL_SIZE, PROFILE
from dataset import CACHE, CACHE_SHA, DOMAINS, MODEL, ORDERS, OUT, PHASES, WEIGHTS, digest, grams, save

ARMS = ("repeat-current", "real-replay", "synthetic-replay")
RATE = 0.0002
REVISION = PROFILE.revision
START = time.monotonic()
KEYS = ("load", "training", "generation", "evaluation", "export_verify")
COMMON = dict(local_files_only=True, trust_remote_code=False, use_safetensors=True,
              dtype=torch.float32, attn_implementation="sdpa")

def event(**values):
    with (OUT/"events.jsonl").open("a", buffering=1) as log:
        print(json.dumps({"utc_epoch": time.time(), **values}, allow_nan=False), file=log)

@contextlib.contextmanager
def timer(times, key):
    t = time.monotonic()
    try:
        yield
    finally:
        times[key] += time.monotonic() - t

@contextlib.contextmanager
def paced():
    t = time.monotonic()
    yield
    torch.cuda.synchronize()
    # Leave at least as much idle time as the entire measured work interval.
    time.sleep(max(0.008, (time.monotonic()-t)*1.2))

def base_model():
    return AutoModelForCausalLM.from_pretrained(MODEL, **COMMON).to("cuda").eval()

def student(seed):
    torch.manual_seed(1049+seed)
    model = get_peft_model(base_model(), LoraConfig(
        r=12, lora_alpha=24, lora_dropout=0, target_modules=["c_attn"],
        fan_in_fan_out=True, bias="none", task_type="CAUSAL_LM"))
    model.eval()  # Disable all dropout, while retaining gradients for LoRA.
    names = [n for n,p in model.named_parameters() if p.requires_grad]
    if model.config.n_layer != PROFILE.layers or len(names) != 2 * PROFILE.layers or any("lora_" not in n for n in names):
        raise ValueError(f"Expected two trainable factors in each of {PROFILE.layers} attention modules")
    return model

def nll(model, batch):
    batch = batch.long().to("cuda")
    logits = model(batch[:,:-1], use_cache=False).logits
    losses = F.cross_entropy(logits.transpose(1,2), batch[:,1:], reduction="none")
    return losses.mean(dim=1)

@torch.inference_mode()
def evaluate(model, valid):
    results = {}
    for domain, rows in valid.items():
        values = []
        for batch in rows.split(PROFILE.eval_microbatch):
            with paced():
                values.extend(nll(model,batch).cpu().tolist())
        if not all(map(math.isfinite, values)):
            raise ValueError(f"Nonfinite NLL on {domain}")
        results[domain] = values
    return results

def average(rows):
    return {d:sum(v)/len(v) for d,v in rows.items()}

def sources(size,seed):
    rng = random.Random(seed+3000)
    pool=[]; result={}
    for i in range(size):
        if (i+1)%8==0:
            result[i]=rng.choice(pool)
        if len(pool)<32:
            pool.append(i)
        else:
            j=rng.randrange(i+1)
            if j<32:
                pool[j]=i
    return result

@torch.inference_mode()
def generate(model, row, seed, validation_grams):
    prefix=row[:16].long().view(1,-1).to("cuda")
    rand=torch.Generator(device="cuda").manual_seed(seed)
    ids=prefix
    with model.disable_adapter():
        past=None
        parts=[prefix]
        for _ in range(49):
            with paced():
                result=model(ids,past_key_values=past,use_cache=True)
                vals,indices=result.logits[:,-1,:].topk(40)
                ids=indices.gather(1,torch.multinomial(vals.softmax(dim=-1),1,generator=rand))
                past=result.past_key_values
            parts.append(ids)
    window=torch.cat(parts,dim=1).flatten().cpu()
    if not torch.equal(row[:16].long(), window[:16]) or not validation_grams.isdisjoint(grams(window)):
        raise ValueError("Synthetic window failed prefix/holdout checks")
    return window

def update(model, optimizer, batch):
    optimizer.zero_grad(set_to_none=True)
    value=0.
    for micro in batch.split(PROFILE.train_microbatch):
        with paced():
            losses=nll(model,micro)
            obj=losses.sum()/len(batch)
            if not torch.isfinite(obj): raise ValueError("Nonfinite training loss")
            obj.backward()
            value+=obj.detach().item()
    with paced():
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
        optimizer.step()
    return value

def final_export(model, case_dir, probe, calibration=False):
    stage=case_dir/"export.pending"
    final=case_dir/"final"
    if stage.exists() or final.exists():
        raise FileExistsError(case_dir)
    with torch.inference_mode(), paced():
        original=nll(model,probe).cpu()
    model.save_pretrained(stage,safe_serialization=True,save_embedding_layers=False)
    # On XL the base alone occupies about 5.8 GiB. Load a separate adapter
    # from disk onto the frozen backbone to avoid holding two XL bases on GPU.
    if MODEL_SIZE == "xl":
        model.load_adapter(stage, adapter_name="export_check", is_trainable=False)
        model.set_adapter("export_check")
        saved = model.eval()
    else:
        saved = PeftModel.from_pretrained(base_model(), stage, is_trainable=False).eval()
    with torch.inference_mode(), paced():
        loaded=nll(saved,probe).cpu()
    if not torch.allclose(original,loaded,rtol=0.,atol=1e-5):
        raise ValueError(f"Reload mismatch {original} vs {loaded}")
    info={"base_revision":REVISION,"base_sha256":WEIGHTS,"adapter_sha256":digest(stage/"adapter_model.safetensors"),
          "probe_nll":loaded.tolist(),"max_reload_delta":(loaded-original).abs().max().item()}
    save(stage/"provenance.json",info)
    if calibration:
        shutil.rmtree(stage)
    else:
        stage.rename(final)
    if MODEL_SIZE == "xl":
        model.set_adapter("default")
        model.delete_adapter("export_check")
    del saved
    torch.cuda.empty_cache()
    return info

def stream(cache, plan, seed, order):
    rows, labels = [], []
    for block in ORDERS[order]:
        domain=PHASES[block]
        rows.append(cache["train"][domain][plan["train"][str(seed)][block],:65].long())
        labels.append(domain)
    return torch.cat(rows), labels

def initial_inputs():
    if (MODEL/"huggingface-revision.txt").read_text().strip()!=REVISION:
        raise ValueError("Wrong base revision")
    if torch.cuda.device_count()!=1: raise ValueError("Expected one visible GPU")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(PROFILE.vram_fraction)
    cache=torch.load(CACHE,weights_only=True,mmap=True,map_location="cpu")
    plan=json.loads((OUT/"selection.json").read_bytes())
    if plan["model_sha256"]!=WEIGHTS or plan["cache_sha256"]!=CACHE_SHA: raise ValueError("Wrong inputs")
    valid={d:cache["val"][d][plan["validation"][d]].long() for d in DOMAINS}
    vg=set().union(*(set(grams(row)) for rows in valid.values() for row in rows))
    return cache,plan,valid,vg

def calibrate(cache,plan,valid,vg):
    times=dict.fromkeys(KEYS,0.)
    case=OUT/"calibration"
    case.mkdir(exist_ok=True)
    with timer(times,"load"):
        model=student(0)
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=RATE,weight_decay=0.)
    rows,_=stream(cache,plan,0,"original")
    with timer(times,"evaluation"):
        with model.disable_adapter():
            baseline=evaluate(model,valid)
    # The untrained adapter must reproduce the true bare-backbone reference.
    with torch.inference_mode(), paced():
        check=nll(model,valid["code"][:2]).cpu()
    if max(abs(a-b) for a,b in zip(check.tolist(), baseline["code"][:2]))>2e-5:
        raise ValueError("Base/adapter initialization differs")
    save(OUT/"baseline.json",dict(nll=average(baseline),per_window=baseline,
         validation=plan["validation"],model_sha256=WEIGHTS,cache_sha256=CACHE_SHA,
         seconds=times["evaluation"],tokens_per_domain=24*256))
    parameter_counts = {
        "base": sum(p.numel() for p in model.parameters() if not p.requires_grad),
        "lora": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    steps=[]; generations=[]
    for step in range(4):
        t=time.monotonic()
        synthetic=generate(model,rows[step],4000+step,vg)
        generations.append(time.monotonic()-t)
        t=time.monotonic()
        update(model,optimizer,torch.cat((rows[8*step:8*step+8],synthetic[None])))
        steps.append(time.monotonic()-t)
    times["training"]=sum(steps);times["generation"]=sum(generations)
    with timer(times,"export_verify"):
        final_export(model,case,valid["code"][:2],True)
    t=time.monotonic()
    evaluate(model,valid)
    sweep=max(times["evaluation"],time.monotonic()-t)
    estimates={"step_max":max(steps),"gen_max":max(generations),"eval_sweep":sweep,
               "load":times["load"],"export":times["export_verify"]}
    # Four seed/order groups, three arms per group. Five identical holdout sweeps per arm.
    projected=12*(times["load"]+40*max(steps)+5*sweep+times["export_verify"])+4*40*max(generations)
    save(OUT/"calibration.json", dict(seconds=times,steps=steps,generations=generations,estimate=estimates,
         forecast_seconds=projected,conservative_seconds=projected*1.6+600,
         control_forecast_seconds=times["load"]+40*max(steps)+5*sweep+times["export_verify"],
         model_size=MODEL_SIZE,parameters=parameter_counts,model_sha256=WEIGHTS,
         peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
         total_seconds=time.monotonic()-START))
    event(stage="calibration_done",raw_forecast_s=projected)

def run_case(cache,plan,valid,vg,seed,order,arm,base):
    case=OUT/f"{order}-s{seed}-{arm}"
    if case.exists():
        previous=json.loads((case/"result.json").read_bytes())
        export=case/"final"/"adapter_model.safetensors"
        if ((previous["seed"],previous["order"],previous["arm"])!=(seed,order,arm)
                or previous["base"]!=base or len(previous["phases"])!=5 or previous["updates"]!=40
                or digest(export)!=previous["export"]["adapter_sha256"]):
            raise ValueError(f"Existing result failed integrity check: {case}")
        event(stage="case_already_verified",case=case.name)
        return
    case.mkdir()
    t0=time.monotonic()
    times=dict.fromkeys(KEYS,0.)
    with timer(times,"load"):
        model=student(seed)
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=RATE,weight_decay=0.)
    rows,labels=stream(cache,plan,seed,order)
    replay=sources(len(rows),seed)
    phases=[]; trace=[]
    event(stage="case_start",case=case.name)
    for phase,domain in enumerate(labels):
        step_losses=[]
        for pos in range(phase*64,phase*64+64,8):
            i=pos+7; src=replay[i]
            if not 0<=src<i: raise ValueError("Noncausal replay")
            if arm=="synthetic-replay":
                with timer(times,"generation"):
                    extra=generate(model,rows[src],4000+seed*100000+src,vg)
            else:
                extra=rows[i if arm=="repeat-current" else src]
            with timer(times,"training"):
                step_losses.append(update(model,optimizer,torch.cat((rows[pos:pos+8],extra[None]))))
            trace.append(dict(step=len(trace)+1,source=src if arm!="repeat-current" else i))
        with timer(times,"evaluation"):
            vals=evaluate(model,valid)
        metrics=average(vals)
        phases.append(dict(phase=phase+1,domain=domain,nll=metrics,per_window=vals,
                           delta_base={d:metrics[d]-base[d] for d in DOMAINS},step_losses=step_losses))
        save(case/"phases.json",phases)
        event(stage="phase_done",case=case.name,phase=phase+1,seconds=time.monotonic()-t0)
    with timer(times,"export_verify"):
        export=final_export(model,case,valid["code"][:2])
    result=dict(seed=seed,order=order,arm=arm,phases=phases,timing_seconds=times,
                wall_seconds=time.monotonic()-t0,training_plus_generation=times["training"]+times["generation"],
                base=base,export=export,replay=trace,updates=40,trained_target_tokens=40*9*64,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    save(case/"result.json",result)
    event(stage="case_done",case=case.name,seconds=result["wall_seconds"])
    del optimizer,model
    torch.cuda.empty_cache()

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["calibrate","matrix","control"])
    args=parser.parse_args()
    inputs=initial_inputs()
    if args.mode=="calibrate":
        calibrate(*inputs)
    else:
        baseline=json.loads((OUT/"baseline.json").read_bytes())["nll"]
        if args.mode == "control":
            torch.cuda.reset_peak_memory_stats()
            run_case(*inputs,0,"original","repeat-current",baseline)
            event(stage="control_done",seconds=time.monotonic()-START)
            sys.exit(0)
        for seed in [0,1]:
            for order in ORDERS:
                for arm in ARMS:
                    torch.cuda.reset_peak_memory_stats()
                    run_case(*inputs,seed,order,arm,baseline)
        event(stage="matrix_done",seconds=time.monotonic()-START)
