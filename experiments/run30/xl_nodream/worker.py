"""Full GPT-2 XL, sharded Adam, exact Run 30 text stream."""
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import time

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl, apply_activation_checkpointing, checkpoint_wrapper,
)
from torch.nn import functional as F
from transformers import AutoModelForCausalLM
from transformers.models.gpt2.modeling_gpt2 import GPT2Block
import replay_runtime as run30
from fixed_core import text_plan

OUT=Path("/out")
REF=Path("/reference/run30_gpt2medium")
MODEL=Path("/model")
PARAMS=1557611200
ARM="finetune_nodream"

def load_json(p):
    return json.loads(p.read_bytes())

def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def dump(name, record):
    path=OUT/name
    tmp=path.with_suffix(".pending")
    tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def stage(name,**info):
    if dist.get_rank()==0:
        dump("progress.json",dict(stage=name,epoch=time.time(),**info))

def check_inputs():
    assert file_sha(REF/"data30_gpt2-medium_T256.pt")=="20e903bceabe9c281cb155253b91712bda9495c9cb872b78fd1f41998b59a4c2"
    assert file_sha(REF/"settings30.json")=="0a725e7d9c7782ee59ceba4daa1f88ac079195912f88518b1cc3203e77fc9bec"
    assert file_sha(MODEL/"model.safetensors")=="0f8b28eb05a8075f48b61b6f35332978c74fc7763fa9fb4051a1c30511736a6a"
    assert file_sha(MODEL/"tokenizer.json")=="8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"

def build(device):
    m=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,use_safetensors=True,
                attn_implementation="sdpa",dtype=torch.float32,device_map={"":device}).eval()
    assert m.config.n_layer==48 and m.lm_head.weight is m.transformer.wte.weight
    assert sum(p.numel() for p in m.parameters() if p.requires_grad)==PARAMS
    wrapper=FSDP(m,auto_wrap_policy=ModuleWrapPolicy({GPT2Block}),device_id=device,
                 use_orig_params=False,limit_all_gathers=True,backward_prefetch=None)
    apply_activation_checkpointing(wrapper,
        checkpoint_wrapper_fn=lambda mod:checkpoint_wrapper(mod,checkpoint_impl=CheckpointImpl.NO_REENTRANT),
        check_fn=lambda mod:isinstance(mod,GPT2Block))
    return wrapper

def load_day(data,cfg,day):
    rows=run30.night_windows(data,cfg,day)
    fit,batches=text_plan(len(rows),cfg["ref"],cfg["batch"],cfg["passes"],0,day)
    assert rows.shape==(640,257) and len(fit)==608 and len(batches)==114
    return rows,batches

class SplitAdam:
    """Keep selected Adam tensors and their master parameters on CPU."""
    def __init__(self,parameters,lr,cpu_elements=40_000_000):
        ordered=sorted(parameters,key=lambda p:p.numel(),reverse=True)
        offloaded=[]
        total=0
        while total<cpu_elements:
            p=ordered.pop(0)
            offloaded.append(p)
            total+=p.numel()
        self.pairs=[(p,torch.nn.Parameter(p.detach().to("cpu", copy=True))) for p in offloaded]
        self.local=torch.optim.Adam(ordered,lr=lr,foreach=False)
        self.cpu=torch.optim.Adam([p for _,p in self.pairs],lr=lr,foreach=False)

    def zero_grad(self,set_to_none=True):
        self.local.zero_grad(set_to_none=set_to_none)
        self.cpu.zero_grad(set_to_none=set_to_none)
        for live,_ in self.pairs:
            live.grad=None

    @torch.no_grad()
    def step(self):
        self.local.step()
        for live,master in self.pairs:
            assert live.grad is not None
            master.grad=live.grad.detach().cpu()
            live.grad=None
        self.cpu.step()
        for live,master in self.pairs:
            live.copy_(master)

    def state_dict(self):
        return dict(state=dict(local=self.local.state_dict(),cpu=self.cpu.state_dict()))

    def load_state_dict(self,state):
        self.local.load_state_dict(state["state"]["local"])
        self.cpu.load_state_dict(state["state"]["cpu"])
        with torch.no_grad():
            for live,master in self.pairs:
                master.copy_(live)

def train_step(model,opt,rows,device):
    world=dist.get_world_size()
    x=rows.tensor_split(world)[dist.get_rank()].to(device,dtype=torch.long)
    opt.zero_grad(set_to_none=True)
    logit=model(x[:,:-1],use_cache=False).logits
    tokens=rows.size(0)*(x.shape[1]-1)
    loss=F.cross_entropy(logit.reshape(-1,logit.shape[-1]),x[:,1:].reshape(-1),reduction="sum")*world/tokens
    del logit
    loss.backward()
    norm=model.clip_grad_norm_(1.)
    assert torch.isfinite(norm)
    opt.step()
    opt.zero_grad(set_to_none=True)
    dist.all_reduce(loss.detach(),op=dist.ReduceOp.AVG)
    return float(loss.detach()),float(norm.detach())

@torch.no_grad()
def eval_set(model,rows,device):
    total=torch.zeros(2,dtype=torch.float64,device=device)
    for part in torch.arange(len(rows)).split(16):
        count=len(part)
        world=dist.get_world_size()
        ix=torch.arange(((count+world-1)//world)*world).chunk(world)[dist.get_rank()]
        idx=part[ix%count]
        valid=ix<count
        x=rows[idx].to(device,dtype=torch.long)
        logits=model(x[:,:-1],use_cache=False).logits
        loss=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),x[:,1:].reshape(-1),reduction="none")
        total[0]+=loss.reshape(len(x),-1)[valid.to(device)].sum(dtype=torch.float64)
        total[1]+=int(valid.sum())*(x.shape[1]-1)
    dist.all_reduce(total)
    return float(total[0]/total[1])

def pilot(model,opt,data,cfg,device):
    rows,batches=load_day(data,cfg,1)
    times=[]
    for i,b in enumerate(batches[:12]):
        start=time.monotonic()
        loss,norm=train_step(model,opt,rows[b],device)
        sec=time.monotonic()-start
        times.append(sec)
        if dist.get_rank()==0:
            print("step",i+1,round(sec,3),loss,norm,flush=True)
            stage("pilot_step",step=i+1,step_seconds=times,loss=loss,grad_norm=norm)
    begin=time.monotonic()
    ce=eval_set(model,data["val"]["code"][:128],device)
    ev=time.monotonic()-begin
    mem=torch.tensor(torch.cuda.max_memory_reserved(device),dtype=torch.int64,device=device)
    mems=[torch.empty_like(mem) for i in range(dist.get_world_size())]
    dist.all_gather(mems,mem)
    if dist.get_rank()==0:
        forecast=4332*median(times[2:])+39*8*ev+38*30+600
        dump("pilot.json",dict(step_s=times,ce_code=ce,eval_128_s=ev,
            vram_mib=[int(m)/2**20 for m in mems],forecast_s=forecast,parameters=PARAMS))

def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    rank=int(os.environ["LOCAL_RANK"])
    device=torch.device("cuda",rank)
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(.82,device)
    dist.init_process_group("nccl",device_id=device)
    try:
        if rank==0:
            check_inputs()
        dist.barrier()
        data=torch.load(REF/"data30_gpt2-medium_T256.pt",weights_only=True,map_location="cpu",mmap=True)
        cfg=load_json(REF/"settings30.json")["A"]
        model=build(device)
        opt=SplitAdam(model.parameters(),lr=cfg["ft_lr"])
        pilot(model,opt,data,cfg,device)
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    else:
        dist.destroy_process_group()

if __name__=="__main__":
    main()
