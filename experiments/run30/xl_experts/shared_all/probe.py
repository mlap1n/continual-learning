"""Check an actual XL batch with all Adam states resident."""
from time import monotonic
import torch

import replay_runtime as run30
from block_lora import SHARED, Teacher
from parallel_dreams import CHUNK, verify_sampler
from train import OUT, dump


def check(exp):
    assert len(exp.generators)==3
    assert exp.head.trainable_count==122_943_072
    exp.mark("sampler_parity")
    adapters=exp.head.snapshots()
    verify_sampler(run30,exp.generators,Teacher,(adapters[SHARED],adapters[0]),exp.cfg)
    del adapters
    exp.mark("generation_probe",generation_chunk=CHUNK,generators=len(exp.generators))
    t=monotonic()
    pools,teacher_s=exp.dreams([CHUNK,CHUNK,0,0,0,CHUNK],1)
    elapsed=monotonic()-t
    assert set(pools)=={0,1,5}
    assert all(v[0].shape==(CHUNK,129) and v[1].shape==(CHUNK,128,32) for v in pools.values())
    exp.mark("adam_memory_probe")
    for p in exp.head.parameters():
        p.grad=torch.zeros_like(p)
    exp.opt.step()
    exp.opt.zero_grad(set_to_none=True)
    assert not any(p.requires_grad for p in exp.model.parameters())
    exp.mark("training_probe")
    rows=exp.data["train"]["code"][:16]
    t=monotonic()
    exp.update(rows,torch.zeros(16,dtype=torch.long),rows[:,1:])
    text_s=monotonic()-t
    assert all(bool(a.up.weight.ne(0).any()) for a in exp.head.adapters[0])
    assert not any(bool(a.up.weight.ne(0).any()) for a in exp.head.adapters[SHARED])
    x,p,i=pools[0]
    t=monotonic()
    exp.update(x,torch.zeros(CHUNK,dtype=torch.long),p,i)
    domain_s=monotonic()-t
    prev=[p.detach().cpu().clone() for a in exp.head.adapters[:5] for p in a.parameters()]
    x,p,i=pools[SHARED]
    t=monotonic()
    exp.update(x,torch.full((CHUNK,),SHARED,dtype=torch.long),p,i)
    shared_s=monotonic()-t
    assert all(bool(a.up.weight.ne(0).any()) for a in exp.head.adapters[SHARED])
    now=[p.detach().cpu() for a in exp.head.adapters[:5] for p in a.parameters()]
    assert all(torch.equal(a,b) for a,b in zip(prev,now))
    assert exp.router.regression.shape[-1]==5
    exp.val_n=exp.drift_n=4
    evaluation=exp.evaluate()
    assert len(evaluation["sets"])==8
    report=dict(token_parity=True,targets_parity=True,shared_step_isolated=True,
        generator_gpus=3,chunk=CHUNK,pool_windows=3*CHUNK,generation_seconds=elapsed,
        teacher_seconds=teacher_s,text_step_seconds=text_s,domain_dream_step_seconds=domain_s,
        shared_dream_step_seconds=shared_s,adapter_count=6,projections_per_adapter=193,
        trainable_parameters=exp.head.trainable_count,
        peak_vram_mib=[round(torch.cuda.max_memory_reserved(i)/2**20) for i in range(4)])
    dump(OUT/"probe.json",report)
    exp.mark("probe_completed")
    print(report,flush=True)
