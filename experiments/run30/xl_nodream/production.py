"""Preserve Run 30 text updates and export the final full XL model."""
from gc import collect
import json
import os
from pathlib import Path
from statistics import median
import shutil
import time

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, FullStateDictConfig, StateDictType
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM
from worker import (ARM,MODEL,OUT,REF,SplitAdam,build,check_inputs,dump,eval_set,
                    file_sha,load_day,load_json,stage,train_step)

def fsync_dir(path):
    fd=os.open(path,os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def save_checkpoint(model,opt,day,recs):
    rank=dist.get_rank()
    work=OUT/f"last-day{day:02d}.pending"
    target=work.with_suffix("")
    old=load_json(OUT/"checkpoint.json") if (OUT/"checkpoint.json").is_file() else None
    if rank==0:
        work.mkdir()
    dist.barrier()
    values=dict(day=day,rank=rank,world=dist.get_world_size(),
                shards={key:p.detach() for key,p in model.named_parameters()},
                optim=opt.state_dict(),cpu_rng=torch.get_rng_state(),
                gpu_rng=torch.cuda.get_rng_state())
    filename=f"rank-{rank:02d}.pt"
    with (work/filename).open("wb") as stream:
        torch.save(values,stream)
        stream.flush()
        os.fsync(stream.fileno())
    check=torch.load(work/filename,mmap=True,weights_only=True,map_location="cpu")
    assert check["day"]==day and check["rank"]==rank and check["optim"]["state"]
    assert check["shards"].keys()==values["shards"].keys()
    assert all(v.shape==values["shards"][k].shape for k,v in check["shards"].items())
    del check,values
    dist.barrier()
    if rank==0:
        dump_record=work/"records.json"
        dump_record.write_bytes(json.dumps(recs,allow_nan=False).encode())
        with dump_record.open("rb") as file:
            os.fsync(file.fileno())
        fsync_dir(work)
        work.rename(target)
        fsync_dir(OUT)
        dump("checkpoint.json",dict(day=day,path=target.name,steps=114*day,
             bytes=sum(p.stat().st_size for p in target.glob("rank-*.pt")),epoch=time.time()))
        with (OUT/"checkpoint.json").open("rb") as marker:
            os.fsync(marker.fileno())
        fsync_dir(OUT)
        if old is not None and old["path"]!=target.name:
            previous=OUT/old["path"]
            assert previous.parent==OUT and previous.name==f"last-day{old['day']:02d}"
            shutil.rmtree(previous)
    dist.barrier()

def restore(model,opt,device):
    marker=OUT/"checkpoint.json"
    if not marker.is_file():
        return []
    meta=load_json(marker)
    root=OUT/meta["path"]
    rank=dist.get_rank()
    assert root.parent==OUT and root.name==f"last-day{meta['day']:02d}"
    state=torch.load(root/f"rank-{rank:02d}.pt",weights_only=True,map_location="cpu",mmap=True)
    assert (state["day"],state["world"],state["rank"])==(meta["day"],dist.get_world_size(),rank)
    params=dict(model.named_parameters())
    assert params.keys()==state["shards"].keys()
    with torch.no_grad():
        for key,p in params.items():
            p.copy_(state["shards"][key])
    opt.load_state_dict(state["optim"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["gpu_rng"],device)
    return load_json(root/"records.json")

def export(model,rows,device):
    expected=eval_set(model,rows,device)
    with FSDP.state_dict_type(model,StateDictType.FULL_STATE_DICT,
                              FullStateDictConfig(offload_to_cpu=True,rank0_only=True)):
        state=model.state_dict()
    if dist.get_rank()==0:
        tmp=OUT/"final.pending"
        tmp.mkdir()
        assert torch.equal(state["lm_head.weight"],state["transformer.wte.weight"])
        del state["lm_head.weight"]
        assert sum(t.numel() for t in state.values())==1557611200
        save_file(state,tmp/"model.safetensors",metadata={"format":"pt"})
        del state
        collect()
        for filename in ("config.json","generation_config.json","tokenizer.json",
                         "tokenizer_config.json","vocab.json","merges.txt"):
            shutil.copyfile(MODEL/filename,tmp/filename)
        check=AutoModelForCausalLM.from_pretrained(tmp,local_files_only=True,use_safetensors=True,
            attn_implementation="sdpa",dtype=torch.float32).eval()
        assert check.lm_head.weight is check.transformer.wte.weight
        with torch.inference_mode():
            x=rows.long()
            logits=check(x[:,:-1],use_cache=False).logits
            actual=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),x[:,1:].reshape(-1)).item()
        assert abs(actual-expected)<1e-3
        meta=dict(arm=ARM,model="gpt2-xl",seed=0,nights=38,optimizer_steps=4332,
                  weights_sha256=file_sha(tmp/"model.safetensors"),reload_delta=abs(actual-expected))
        (tmp/"verification.json").write_text(json.dumps(meta,indent=2))
        tmp.rename(OUT/"final")
    dist.barrier()

def verify_optimizer():
    p=torch.nn.Parameter(torch.tensor([0.3,1.1]))
    q=torch.nn.Parameter(torch.tensor([-0.5]))
    expected=[torch.nn.Parameter(t.detach().clone()) for t in (p,q)]
    original=torch.optim.Adam(expected,lr=3e-5,foreach=False)
    staged=SplitAdam((p,q),lr=3e-5,cpu_elements=2)
    for step in range(5):
        original.zero_grad()
        staged.zero_grad()
        for src,dst in zip(expected,(p,q)):
            src.grad=torch.full_like(src,0.2+step)
            dst.grad=src.grad.clone()
        original.step()
        staged.step()
        for src,dst in zip(expected,(p,q)):
            torch.testing.assert_close(src,dst,rtol=0,atol=0)

def assess(model,sets,device):
    return {name:eval_set(model,rows,device) for name,rows in sets.items()}

def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    rank=int(os.environ["LOCAL_RANK"])
    device=torch.device("cuda",rank)
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(.82,device)
    dist.init_process_group("nccl",device_id=device)
    try:
        stage("checking_inputs")
        protocol=load_json(OUT/"protocol.json")
        assert protocol["seed"]==0 and protocol["days"]==38
        fresh_path=Path("/audit/windows.pt")
        if rank==0:
            check_inputs()
            verify_optimizer()
            assert file_sha(fresh_path)==load_json(Path("/audit/selection.json"))["windows_file_sha256"]
        dist.barrier()
        data=torch.load(REF/"data30_gpt2-medium_T256.pt",weights_only=True,map_location="cpu",mmap=True)
        cfg=load_json(REF/"settings30.json")["A"]
        fresh=torch.load(fresh_path,weights_only=True,map_location="cpu",mmap=True)["fresh"]
        archive=data["val"]
        assert sum(len(v) for v in archive.values())==1024 and sum(len(v["rows"]) for v in fresh.values())==4203
        assert set(archive)==set(fresh)
        out_of_sample={k:v["rows"] for k,v in fresh.items()}
        stage("building_model")
        model=build(device)
        opt=SplitAdam(model.parameters(),lr=protocol["learning_rate"])
        records=restore(model,opt,device)
        if not records:
            stage("baseline_archive")
            baseline=assess(model,archive,device)
            stage("baseline_fresh")
            baseline_fresh=assess(model,out_of_sample,device)
            records=[dict(day=0,archive_nll=baseline,fresh_nll=baseline_fresh)]
        stage("ready",day=records[-1]["day"],next_day=records[-1]["day"]+1)
        if rank==0:
            dump("records.json",records)
        for day in range(records[-1]["day"]+1,39):
            beg=time.monotonic()
            rows,batches=load_day(data,cfg,day)
            step_times=[]
            losses=[]
            for j,idx in enumerate(batches,1):
                t=time.monotonic()
                value,_=train_step(model,opt,rows[idx],device)
                step_times.append(time.monotonic()-t)
                losses.append(value)
                if j in (1,2) or j%10==0:
                    stage("training",day=day,text_steps=j,dream_steps=0,step_s=step_times[-1],loss=value)
            record=dict(day=day,text_steps=114,dream_steps=0,train_loss=sum(losses)/114,
                        train_seconds=sum(step_times),median_step_s=median(step_times))
            stage("evaluation_archive",day=day)
            measured=assess(model,archive,device)
            record["archive_nll"]=measured
            if day==38:
                stage("evaluation_fresh",day=day)
                record["fresh_nll"]=assess(model,out_of_sample,device)
            record["wall_without_checkpoint_s"]=time.monotonic()-beg
            records.append(record)
            interval=protocol["checkpoint_interval_days"]
            checkpoint_seconds=0.
            if day in (1,38) or day%interval==0:
                stage("checkpoint",day=day)
                before=time.monotonic()
                save_checkpoint(model,opt,day,records)
                checkpoint_seconds=time.monotonic()-before
            if rank==0:
                dump("records.json",records)
                if day==1:
                    n_writes=sum(i%interval==0 or i==38 for i in range(2,39))
                    eta=1.1*(37*record["wall_without_checkpoint_s"]+n_writes*checkpoint_seconds)+720
                    dump("forecast-day1.json",dict(remaining_s=eta,end_epoch=time.time()+eta,
                             checkpoint_seconds=checkpoint_seconds))
            dist.barrier()
        assert len(records)==39 and sum(r["text_steps"] for r in records[1:])==4332
        if not (OUT/"final/verification.json").is_file():
            stage("export",day=38)
            export(model,archive["code"][:4],device)
        if rank==0:
            panels={}
            for panel in ("archive_nll","fresh_nll"):
                old,new=records[0][panel],records[-1][panel]
                values={d:dict(base=old[d],finetune_nodream=new[d],nll_reduction=old[d]-new[d]) for d in old}
                if panel=="fresh_nll":
                    assert all(len(out_of_sample[d])==protocol["fresh_eval_counts"][d] for d in new)
                panels[panel]=values
            dump("comparison.json",dict(arm=ARM,model="gpt2-xl",seed=0,day=38,panels=panels))
        stage("completed",day=38)
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    else:
        dist.destroy_process_group()

if __name__=="__main__":
    main()
