"""Atomic daily Run 30 restart image. Only the last committed day is retained."""
import hashlib
import json
import os
import time
from pathlib import Path

import torch

def sync_dir(folder):
    fd=os.open(folder,os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def state_fingerprint(expert):
    parts=hashlib.sha256()
    for p in expert.params():
        state=expert.opt.state[p]
        for x in (p.detach(),state["exp_avg"],state["exp_avg_sq"],state["step"]):
            v=x.reshape(-1)
            parts.update(v[::max(1,v.numel()//19)][:19].contiguous().cpu().numpy().tobytes())
    return parts.hexdigest()

def validate(state, signature):
    day=state["day"]
    if state["version"]!=1 or state["signature"]!=signature or not 1<=day<=38:
        raise ValueError("Incompatible checkpoint")
    if len(state["records"])!=day+1 or state["records"][-1]["night"]!=day or state["expert"]["nights"]!=day:
        raise ValueError("Checkpoint day, learner and records disagree")
    if state["sequence"]!=114*day or not state["expert"]["opt"]["state"]:
        raise ValueError("Checkpoint update count or Adam state is invalid")
    return day

class DailyCheckpoint:
    def __init__(self, folder, signature):
        self.path=Path(folder)/"last.pt"
        self.signature=signature

    def save(self, expert, store, refs, records, sequence):
        day=records[-1]["night"]
        data=dict(version=1,signature=self.signature,day=day,expert=expert.state(),store=store.state(),
                  refs=refs.state(),records=records,sequence=sequence,cpu_rng=torch.get_rng_state(),
                  gpu_rng=torch.cuda.get_rng_state_all(),fingerprint=state_fingerprint(expert))
        validate(data,self.signature)
        temporary=self.path.with_name("last.pending.pt")
        t=time.monotonic()
        with temporary.open("wb") as stream:
            torch.save(data,stream)
            stream.flush()
            os.fsync(stream.fileno())
        del data
        verify=torch.load(temporary,mmap=True,weights_only=True,map_location="cpu")
        assert validate(verify,self.signature)==day
        fingerprint=verify["fingerprint"]
        del verify
        os.replace(temporary,self.path)
        sync_dir(self.path.parent)
        return dict(day=day,optimizer_steps=sequence,bytes=self.path.stat().st_size,
                    fingerprint=fingerprint,seconds=time.monotonic()-t,epoch=time.time())

    def restore(self, replicas, store, refs):
        data=torch.load(self.path,mmap=True,weights_only=True,map_location="cpu")
        day=validate(data,self.signature)
        saved=data["expert"]
        for replica in replicas:
            replica.model.load_state_dict(saved["full"],strict=True)
            replica.opt.load_state_dict(saved["opt"])
            # CPU Adam step counters are mutable. Allocate one copy per replica.
            for state in replica.opt.state.values():
                for key,value in state.items():
                    if torch.is_tensor(value) and value.device.type=="cpu":
                        state[key]=value.clone()
            replica.base_lr=saved["base_lr"]
            replica.set_lr(saved["lr"])
            replica.nights=saved["nights"]
            actual=state_fingerprint(replica)
            if actual!=data["fingerprint"]:
                raise RuntimeError("Weights or Adam state differ from saved checkpoint")
        store.load(data["store"])
        refs.load(data["refs"])
        torch.set_rng_state(data["cpu_rng"])
        torch.cuda.set_rng_state_all(data["gpu_rng"])
        return data["records"],data["sequence"],dict(day=day,next_day=day+1,optimizer_steps=data["sequence"],
            verified_replicas=len(replicas),fingerprint=data["fingerprint"],epoch=time.time())
