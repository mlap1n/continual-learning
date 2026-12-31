import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = Path("/out")
REF = Path("/reference")
REPO = Path("/repo")
BASE = Path("/model")
WEIGHT_SHA = "5f47f3e12f91cd33b662ce7e433b6150ad5512b5884a2cee961b50e9c3bbebce"
CACHE_SHA = "20e903bceabe9c281cb155253b91712bda9495c9cb872b78fd1f41998b59a4c2"
CACHE = REF/"run30_gpt2medium/data30_gpt2-medium_T256.pt"
SETTINGS = REF/"run30_gpt2medium/settings30.json"
KW = dict(dtype=torch.float32,attn_implementation="sdpa",local_files_only=True,use_safetensors=True)
LAYERS = 36

def dump(name, record):
    path = OUT/name
    stage=path.with_suffix(".tmp")
    stage.write_text(json.dumps(record,indent=2,allow_nan=False))
    stage.replace(path)

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(4<<20),b""): h.update(chunk)
    return h.hexdigest()

def model_at(path=BASE):
    mapping={"transformer.wte":0,"transformer.wpe":0,"transformer.drop":0,"transformer.ln_f":1,"lm_head":0}
    mapping.update({f"transformer.h.{i}":int(i>=15) for i in range(LAYERS)})
    if (OUT/"optimizer-layout.json").exists():
        mapping={"":1}
    m=AutoModelForCausalLM.from_pretrained(path,device_map=mapping,**KW).eval()
    assert m.config.n_layer==36 and m.config.n_embd==1280 and m.lm_head.weight is m.transformer.wte.weight
    assert all(p.requires_grad for p in m.parameters())
    return m

def optimizer(m, historic):
    if (OUT/"optimizer-layout.json").exists():
        from offload_adam import OffloadAdam
        return OffloadAdam(m.parameters(),"cuda:0",historic)
    cls = torch.optim.Adam if historic else torch.optim.AdamW
    return cls(m.parameters(),lr=(3e-5 if historic else 2e-4),weight_decay=0.,foreach=False)

def sync():
    for idx in (0,1): torch.cuda.synchronize(idx)
    if torch.cuda.memory_allocated(2): torch.cuda.synchronize(2)

def stamped(fn,*args):
    sync()
    t=time.monotonic()
    value=fn(*args)
    sync()
    return value,time.monotonic()-t

def cool():
    marker=OUT/(".cooldown-"+sys.argv[1])
    while marker.exists():
        time.sleep(.25)

def logits(m,x):
    cool()
    device=m.transformer.wte.weight.device
    return m(x.to(device).long(),use_cache=False).logits

def losses(m,x):
    z=logits(m,x[:,:-1])
    return F.cross_entropy(z.flatten(0,1),x[:,1:].to(z.device).long().reshape(-1),reduction="none").reshape(len(x),-1).mean(1)

def train_step(m,opt,rows,target=None,check=False):
    start=time.monotonic()
    opt.zero_grad(set_to_none=True)
    total=0.
    offset=0
    for part in rows.split(2 if rows.size(1)<=65 else 1):
        if target is None:
            v=losses(m,part).sum()/len(rows)
        else:
            lp=logits(m,part[:,:-1]).log_softmax(-1)
            vv,ii=[w[offset:offset+len(part)].to(lp.device) for w in target]
            q=lp.detach().exp()
            c=(1-vv.sum(-1,keepdim=True)).clamp_min(0)/(1-q.gather(-1,ii).sum(-1,keepdim=True)).clamp_min(1e-6)
            y=(q*c).scatter_(-1,ii,vv)
            v=-(y*lp).sum(-1).mean(1).sum()/len(rows)
        v.backward()
        total+=v.detach().item()
        if target is not None: del lp, vv, ii, q, c, y
        del v
        offset+=len(part)
    if check:
        missing=[n for n,p in m.named_parameters() if p.grad is None]
        if missing: raise RuntimeError(f"Missing gradients: {missing}")
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    opt.zero_grad(set_to_none=True)
    if not math.isfinite(total): raise ValueError(total)
    time.sleep(min(.45,(time.monotonic()-start)*.4))
    return total

@torch.inference_mode()
def synth(teacher,rows,steps,seed,top=0):
    d=teacher.transformer.wte.weight.device
    ids=rows.to(d).long();parts=[ids];past=None
    rng=torch.Generator(device=d).manual_seed(seed)
    for _ in range(steps):
        cool()
        result=teacher(ids,past_key_values=past,use_cache=True,logits_to_keep=1)
        z=result.logits[:,-1,:]
        if top:
            v,i=z.topk(top)
            ids=i.gather(1,torch.multinomial(v.softmax(-1),1,generator=rng))
        else:
            ids=torch.multinomial(z.softmax(-1),1,generator=rng)
        parts.append(ids);past=result.past_key_values
    return torch.cat(parts,dim=1).cpu()

@torch.inference_mode()
def targets(teacher,rows):
    vals=[];ids=[]
    for part in rows.split(2):
        v,i=logits(teacher,part[:,:-1]).softmax(-1).topk(32)
        vals.append(v.cpu());ids.append(i.cpu())
    return torch.cat(vals),torch.cat(ids)

@torch.inference_mode()
def eval_rows(m,rows):
    parts=[]
    for x in rows.split(2):
        t=time.monotonic()
        parts.append(losses(m,x).cpu())
        time.sleep(min(.05,.4*(time.monotonic()-t)))
    return torch.cat(parts).tolist()

def init():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.cuda.device_count()==3
    for i in (0,1): torch.cuda.set_per_process_memory_fraction(.66,i)
    assert (BASE/"huggingface-revision.txt").read_text().strip()=="32b71b12589c2f8d625668d2335a01cac3249519"
    assert sha(BASE/"model.safetensors")==WEIGHT_SHA and sha(CACHE)==CACHE_SHA
    return torch.load(CACHE,weights_only=True,map_location="cpu",mmap=True)

def bench(data, protocol):
    result={"protocol":protocol}
    m, result["load_s"]=stamped(model_at)
    opt=optimizer(m,protocol=="historical")
    params=dict(m.named_parameters())
    result["parameters"]=sum(p.numel() for p in params.values())
    result["trainable_tensors"]=len(params)
    watch={n:p.detach().flatten()[:512].cpu().clone() for n,p in params.items()}
    plan=json.loads((Path("/medium-run/selection.json")).read_bytes())
    allrows=data["train"]["code"]
    hist=protocol=="historical"
    if hist:
        rng=torch.Generator().manual_seed(1000003+7919)
        idx=torch.randperm(640,generator=rng)[32:]
        idx=idx[torch.randperm(len(idx),generator=rng)]
        rows=allrows[idx].long()
    else:
        rows=allrows[plan["train"]["0"][0],:65].long()
    result["text_step_s"]=[]
    for i in range(4):
        batch=rows[16*i:16*i+16] if hist else torch.cat([rows[8*i:8*i+8],rows[8*i+7:8*i+8]])
        value,t=stamped(train_step,m,opt,batch,None,i==0)
        result["text_step_s"].append(t)
        print("text step",i,value,t,flush=True)
        if i==0:
            changed=[n for n,p in params.items() if not torch.equal(watch[n],p.detach().flatten()[:512].cpu())]
            result["changed_tensor_probes"] = len(changed)
            result["unchanged_probes"] = sorted(set(params)-set(changed))
            assert all(any(name.startswith(f"transformer.h.{layer}.") for name in changed) for layer in range(LAYERS))
        dump(protocol+"-bench.partial.json",result)
    teacher=AutoModelForCausalLM.from_pretrained(BASE,device_map={"":2},**KW).eval().requires_grad_(False)
    if hist:
        rng=torch.Generator().manual_seed(2124758)
        starts=torch.randint(50257,(16,1),generator=rng)
        dreams,result["gen_16_s"]=stamped(synth,teacher,starts,144,2124758)
        dreams=dreams[:,16:]
        top,result["target_16_s"]=stamped(targets,teacher,dreams)
        dump(protocol+"-bench.partial.json",result)
        torch.cuda.empty_cache()
        result["dream_step_s"]=[]
        for i in range(3):
            _,t=stamped(train_step,m,opt,dreams,top,False)
            result["dream_step_s"].append(t)
    else:
        _,result["gen_1_s"]=stamped(synth,teacher,rows[:1,:16],49,4000,40)
    _,result["eval_24_s"]=stamped(eval_rows,m,data["val"]["code"][:24])
    result["peak_reserved_mib"]=[torch.cuda.max_memory_reserved(i)/2**20 for i in range(3)]
    dump(protocol+"-bench.json",result)
    print(result,flush=True)

if __name__=="__main__":
    dataset=init()
    mode=sys.argv[1]
    if mode=="layout-check":
        from measure_layout import measure
        measure(dataset)
    elif mode in ("preflight","matrix"):
        import matrix_full
        (matrix_full.preflight if mode=="preflight" else matrix_full.matrix)(dataset)
    else:
        bench(dataset,mode)
