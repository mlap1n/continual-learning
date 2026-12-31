"""Verify the XL memory envelope and both kinds of updates on disposable adapters."""
from time import monotonic
import torch
import replay_runtime as run30

def check(exp):
    from train import OUT, Teacher, dump, encode
    from parallel_dreams import CHUNK, verify_sampler
    from shared_lora import domain_snapshot
    exp.mark("sampler_parity")
    assert len(exp.generators)==3
    verify_sampler(run30,exp.generators,Teacher,domain_snapshot(exp.head,0).cpu(),exp.cfg)
    exp.mark("generation_probe",generation_chunk=CHUNK,generators=len(exp.generators))
    started=monotonic()
    pools,teacher_s=exp.dreams([CHUNK,CHUNK,0,0,0,CHUNK],1)
    elapsed=monotonic()-started
    assert set(pools)=={0,1,5}
    assert all(v[0].shape==(CHUNK,128,1600) and v[1].shape==(CHUNK,128,32) for v in pools.values())
    exp.mark("training_probe")
    rows=exp.data["train"]["code"][:16]
    assert not any(p.requires_grad for p in exp.model.parameters())
    exp.update(encode(exp.model,rows),torch.zeros(16,dtype=torch.long),rows[:,1:])
    assert all(not bool(t.ne(0).any()) for t in (exp.head.adapters[5].up.weight,))
    frozen=[p.detach().cpu().clone() for a in exp.head.adapters[:5] for p in a.parameters()]
    x,p,i=pools[5]
    exp.update(x[:16],torch.full((16,),5,dtype=torch.long),p[:16],i[:16])
    assert bool(exp.head.adapters[0].up.weight.ne(0).any())
    current=[p.detach().cpu() for a in exp.head.adapters[:5] for p in a.parameters()]
    assert all(torch.equal(a,b) for a,b in zip(frozen,current))
    assert exp.router.regression.shape[-1]==5
    assert bool(exp.head.adapters[5].up.weight.ne(0).any())
    exp.val_n=exp.drift_n=4
    nll=exp.evaluate()["sets"]["code"]["top3_ce"]
    report=dict(token_parity=True,targets_parity=True,generator_gpus=3,chunk=CHUNK,
        pool_windows=3*CHUNK,generation_and_encoding_seconds=elapsed,teacher_seconds=teacher_s,
        adapter_count=len(exp.head.adapters),trainable_parameters=exp.head.trainable_count,
        trained_test_adapters=[0,5], shared_step_isolated=True, routed_experts=5,validation_code_top3_nll=nll,peak_vram_mib=[
            round(torch.cuda.max_memory_reserved(i)/2**20) for i in range(4)])
    dump(OUT/"probe.json",report)
    exp.mark("probe_completed")
    print(report,flush=True)
