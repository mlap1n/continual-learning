"""Device and memory adapters for the two full-weight Run 30 arms."""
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
import replay_runtime as G
from three_learners import ThreeLearners
from daily_checkpoint import DailyCheckpoint

OUT = Path("/out")
ARM = "finetune_free"
DEST = OUT / ARM
REF = Path("/reference/run30_gpt2medium")
KW = dict(dtype=torch.float32, local_files_only=True, attn_implementation="sdpa", use_safetensors=True)
cache = {}
costs = []
counts = {"text": 0, "top32": 0}
original_logits = G.Expert.logits


def dump(name, obj):
    path = DEST / name
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)

def stage(name, **extra):
    dump("progress.json", dict(stage=name, epoch=time.time(), **extra))

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def device(expert):
    return expert.model.wte.weight.device

def logits(expert, ids, past=None, cache=False, last=False):
    d = device(expert)
    while (OUT / "node-pressure").exists():
        time.sleep(.2)
    result, state = original_logits(expert, ids.to(device=d, dtype=torch.long), past, cache, last)
    return result.to(ids.device), state

@torch.no_grad()
def token_lp(expert, x, bs):
    outputs = []
    t = time.monotonic()
    for part in x.split(min(4, bs)):
        b = part.long().to(device(expert))
        lg, _ = expert.logits(b[:, :-1])
        outputs.append(lg.log_softmax(-1).gather(-1, b[:, 1:, None]).squeeze(-1).cpu())
    if not expert.frozen and len(x) == 640:
        costs.append((time.monotonic() - t) / len(x))
    return torch.cat(outputs)

@torch.no_grad()
def write(expert, n, length, burn, vocab, gen, chunk=512):
    stage("generation", day=current_day, rows=n, gpu=3)
    native = torch.Generator(device=device(expert))
    native.set_state(gen.get_state())
    result = G.write_dreams(expert, n, length, burn, vocab, native, min(64, chunk))
    gen.set_state(native.get_state())
    return result

@torch.no_grad()
def stats(teacher, dreams, bs):
    stage("dream_targets", day=current_day, rows=len(dreams), gpu=3)
    hs, ss, ts = [], [], []
    for part in dreams.split(min(4, bs)):
        b = part.long().to(device(teacher))
        lg, _ = teacher.logits(b[:, :-1])
        lp = lg.log_softmax(-1)
        h = -(lp.exp() * lp).sum(-1)
        s = -lp.gather(-1, b[:, 1:, None]).squeeze(-1)
        hs.append(h.mean(1).cpu())
        ss.append(s.mean(1).cpu())
        ts.append((s-h).abs().mean(1).cpu())
        v, i = lg.softmax(-1).topk(32, -1)
        v, i = v.cpu(), i.cpu()
        for row, values, indices in zip(part, v, i):
            cache[row.numpy().tobytes()] = (values, indices)
    return dict(entropy=torch.cat(hs), surprisal=torch.cat(ss), typicality=torch.cat(ts),
                unique=torch.tensor([len(set(row.tolist())) / row.numel() for row in dreams]))

def learn(expert, x, rows_total, clip, teacher=None, mode="text", unlike=.1, shrink=0., skip=0, top=None):
    assert mode in counts and not shrink and not skip and top is None and rows_total == len(x) == 16
    if mode=="top32":
        assert teacher is not None and teacher.frozen
    loss, sec, norms = learners.step(x,mode,clip,expert.lr())
    counts[mode] += 1
    timing[mode] += sec
    if sum(counts.values()) in (1,2) or sum(counts.values())%10==0:
        stage("training",day=current_day,steps=dict(counts),seconds=dict(timing),last_mode=mode,
              last_step_s=sec,replica_grad_norms=norms,global_batch=16,shards=[6,5,5])
    return loss

def model_at(i):
    return AutoModelForCausalLM.from_pretrained("/model", device_map={"": i}, **KW).eval()

@torch.no_grad()
def export(model, rows):
    stage("export", day=38)
    folder = DEST / "final.pending"
    model.save_pretrained(folder, safe_serialization=True)
    AutoTokenizer.from_pretrained("/model", local_files_only=True).save_pretrained(folder)
    clone = AutoModelForCausalLM.from_pretrained(folder, **KW).eval()
    x = rows[:2].long()
    a = model(x[:, :-1].to(model.device), use_cache=False).logits.cpu()
    b = clone(x[:, :-1], use_cache=False).logits
    delta = (a.log_softmax(-1).gather(-1, x[:, 1:, None]).mean(1) -
             b.log_softmax(-1).gather(-1, x[:, 1:, None]).mean(1)).abs().max().item()
    assert delta < 1e-4 and clone.lm_head.weight is clone.transformer.wte.weight
    (folder / "verification.json").write_text(json.dumps(dict(reload_delta=delta,
        weights_sha256=sha(folder / "model.safetensors"), nights=38, seed=0, arm=ARM)))
    folder.rename(DEST / "final")

def run():
    global current_day, learners, timing
    current_day=0
    timing={"text":0.,"top32":0.}
    DEST.mkdir(parents=True, exist_ok=True)
    stage("loading")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.cuda.device_count() == 4
    for i in range(4):
        torch.cuda.set_per_process_memory_fraction(.79, i)
    settings = json.loads((REF / "settings30.json").read_bytes())
    A = settings["A"]
    assert sha(REF / "settings30.json") == "0a725e7d9c7782ee59ceba4daa1f88ac079195912f88518b1cc3203e77fc9bec"
    cp = REF / "data30_gpt2-medium_T256.pt"
    assert sha(cp) == "20e903bceabe9c281cb155253b91712bda9495c9cb872b78fd1f41998b59a4c2"
    assert sha(Path("/model/model.safetensors")) == "fc5a354a19255ad494f3d71549390baca1ccf61d1d822b9408971705c687c9cd"
    data = G.load_data(cp)
    assert data["samples_of"] == "gpt2-medium" and len(A["schedule_of"]) == 39
    G.Expert.logits = logits
    torch.manual_seed(0)
    lm = model_at(0)
    assert sum(p.numel() for p in lm.parameters() if p.requires_grad) == 354823168
    e = G.Expert(lm.transformer)
    orig = G.Expert(model_at(3).transformer.requires_grad_(False), frozen=True)
    teacher = G.Expert(model_at(3).transformer.requires_grad_(False), frozen=True)
    replay = ARM == "finetune_free"
    e.base_lr = A["ft_lr"]
    e.opt = torch.optim.Adam(e.params(), lr=e.base_lr, foreach=False)
    assert e.base_lr == 3e-5
    replicas=[e]
    for i in (1,2):
        replica=G.Expert(model_at(i).transformer)
        replica.base_lr=e.base_lr
        replica.opt=torch.optim.Adam(replica.params(),lr=e.base_lr,foreach=False)
        replicas.append(replica)
    learners=ThreeLearners(replicas,cache)
    signature=hashlib.sha256("".join(sha(OUT/name) for name in
        ("worker.py","daily_checkpoint.py","three_learners.py","replay_runtime.py","protocol.json")).encode()).hexdigest()
    checkpoint=DailyCheckpoint(DEST,signature)
    resuming=checkpoint.path.exists()
    if not resuming:
        stage("preflight",training_gpus=[0,1,2],generation_gpu=3)
        real=G.night_windows(data,A,1)[:64]
        gd=torch.Generator(device="cuda:0").manual_seed(2124758)
        generation_s=[]
        for _ in range(3):
            t=time.monotonic()
            generated=write(teacher,64,129,16,50257,gd,64)
            generation_s.append(time.monotonic()-t)
        t=time.monotonic()
        stats(teacher,generated,16)
        target64=time.monotonic()-t
        checks=[learners.check(real[:16],"text")]
        learners.step(real[:16],"text",A["clip"],e.base_lr)
        checks.append(learners.check(generated[:16],"top32"))
        dump("equivalence.json",checks)
        times={"text":[],"top32":[]}
        for j in range(4):
            for mode,rows in [("text",real),("top32",generated)]:
                _,sec,_=learners.step(rows[16*j:16*(j+1)],mode,A["clip"],e.base_lr)
                times[mode].append(sec)
        # Discard each trial optimizer's moments and all trial updates. Reuse the
        # pristine frozen base held on the dedicated card; the real run begins at seed 0.
        for replica in replicas:
            replica.opt.state.clear()
            replica.opt.zero_grad(set_to_none=True)
            replica.model.load_state_dict(orig.model.state_dict(), strict=True)
        for i in range(4):
            torch.cuda.synchronize(i)
            with torch.cuda.device(i):
                torch.cuda.empty_cache()
        learners.sequence=0
        cache.clear()
        torch.manual_seed(0)
        t=time.monotonic()
        token_lp(e, data["val"]["web"][:32],16)
        inference_s_per_row=(time.monotonic()-t)/32
        from statistics import mean
        store_rows=sum(min(A["admit"]*k,A["store"])+min(A["ref"]*k,A["ref_store"]) for k in range(38))
        # Projection includes training, generation, target preparation and allowances for
        # pre/post-night inference, diagnostic KL, validation, growing stores and export.
        estimate=38*(114*mean(times["text"][1:])+274*mean(times["top32"][1:])+33*mean(generation_s)+32*target64)
        estimate+=inference_s_per_row*(38*(2*640+1024+64+256+128)+1024+store_rows)+120
        dump("calibration.json",dict(train_gpus=[0,1,2],gen_gpu=3,generation64_s=generation_s,target64_s=target64,
             step_s=times,eval_s_per_row=inference_s_per_row,forecast_s=estimate,epoch=time.time(),
             samples_per_replica=[6,5,5],trial_updates_discarded=True))
    store = G.Store(A["store"], A.get("protect", 2))
    refs = G.Store(A["ref_store"], fifo=True)
    uni = G.unigram_tables(dict(general=torch.cat([data["general"], data["samples"][:, :257]]), **data["train"]), A["vocab"])
    samples = data["samples"][:A["n_drift"]]
    if resuming:
        stage("restoring")
        recs,learners.sequence,restored=checkpoint.restore(replicas,store,refs)
        dump("resume.json",restored)
        dump("records.json",recs)
    else:
        stage("baseline")
        ev, em, _, _ = G.evaluate(e, orig, data, A, samples[:1], token_lp)
        previous=json.loads((OUT/"verified-baseline.json").read_bytes())
        assert max(abs(ev[k]["ce"]-previous[k]["ce"]) for k in ev)<1e-4
        recs = [dict(night=0, domain=None, kind=None, eval=ev, eval_mix=em, drift=0., drift_mix=0., K=1)]
        dump("records.json", recs)
        dump("ready.json", dict(epoch=time.time(), val={k:len(v) for k,v in data["val"].items()}))
    stop = json.loads((OUT / "protocol.json").read_bytes())["days"]
    if stop not in (1, 38):
        raise ValueError("Expected one verification day or a full cycle")
    if stop == 1 and resuming:
        if len(recs) != 2 or restored["day"] != 1 or learners.sequence != (388 if replay else 114):
            raise RuntimeError("Unexpected day or optimizer step after restart")
        from verify_restart import verify_restart
        verify_restart(checkpoint.path, replicas, store, refs)
        ev, _, dr, _ = G.evaluate(e, orig, data, A, samples, token_lp)
        errors = {k: abs(ev[k]["ce"] - v["ce"]) for k, v in recs[-1]["eval"].items()}
        if len(errors) != 8 or not all(v <= 1e-6 for v in errors.values()) or round(dr, 5) != recs[-1]["drift"]:
            raise RuntimeError("Evaluation changed after restart")
        dump("resume-check.json", dict(**restored, exact_state=True, ce_abs_error=errors, drift=dr))
        stage("completed", day=1)
        return
    for n in range(recs[-1]["night"]+1,stop+1):
        current_day = n
        cache.clear()
        counts.update(text=0, top32=0)
        timing.update(text=0., top32=0.)
        start = time.time()
        stage("night", day=n)
        with torch.no_grad():
            teacher.model.load_state_dict(e.model.state_dict(), strict=True)
        day = G.night_windows(data, A, n)
        record = G.train_day(e, orig, teacher, store, refs, A, day, n, replay, uni,
                             token_lp=token_lp, write=write, stats=stats, learn=learn)
        stage("evaluate", day=n)
        te = time.time()
        ev, em, dr, dm = G.evaluate(e, orig, data, A, samples, token_lp)
        assert len(ev) == 8 and all(math.isfinite(z["ce"]) for z in ev.values())
        assert counts == {"text":114, "top32":274 if replay else 0}
        record.update(eval=ev, eval_mix=em, drift=round(dr,5), drift_mix=round(dm,5), t_eval=time.time()-te,
                      wall_s=time.time()-start, start_epoch=start)
        recs.append(record)
        stage("saving_daily_checkpoint",day=n)
        saved=checkpoint.save(e,store,refs,recs,learners.sequence)
        dump("checkpoint.json",saved)
        dump("records.json",recs)
        if n == 1:
            future_rows = sum(min(A["admit"]*k, A["store"])+min(A["ref"]*k, A["ref_store"]) for k in range(1,38))
            dump("day1.json", dict(arm=ARM, day_s=record["wall_s"], store_s_per_row=costs[-1], future_store_rows=future_rows,
                                   text_steps=counts["text"], dream_steps=counts["top32"], t_eval=record["t_eval"]))
            est=37*(record["wall_s"]+saved["seconds"])+future_rows*costs[-1]+120
            dump("day1-forecast.json",dict(epoch=time.time(),remaining_seconds=est,forecast_end_epoch=time.time()+est))
            if not resuming:
                stage("verified_restart_requested",day=1)
                raise SystemExit(75)
    if stop == 1:
        raise RuntimeError("Expected a fresh process for verification")
    cache.clear()
    if not (DEST/"final/verification.json").is_file():
        export(lm, data["val"]["code"])
    stage("completed", day=38)

if __name__ == "__main__":
    run()
