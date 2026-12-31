"""Device and memory adapters for the two full-weight Run 30 arms."""
import hashlib
import json
import math
import shutil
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
from chat_noise import ChatNoise, digest as sha_rows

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
    if n == 2048:
        dream_markers.update(noise.dream_markers(result))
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
    if mode == "text":
        noise.count_batch(x)
    counts[mode] += 1
    timing[mode] += sec
    if sum(counts.values()) in (1,2) or sum(counts.values())%10==0:
        stage("training",day=current_day,steps=dict(counts),seconds=dict(timing),last_mode=mode,
              noise_rows_seen=noise.seen,last_step_s=sec,replica_grad_norms=norms,global_batch=16,shards=[6,5,5])
    return loss

def model_at(i):
    return AutoModelForCausalLM.from_pretrained("/model", device_map={"": i}, **KW).eval()

@torch.no_grad()
def export(model, rows, day):
    stage("export", day=day)
    target=DEST/("hf75" if day==75 else "final")
    if (target/"verification.json").is_file():
        assert json.loads((target/"verification.json").read_bytes())["nights"]==day
        return target
    folder = DEST / (target.name+".pending")
    folder.mkdir(exist_ok=True)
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
        weights_sha256=sha(folder / "model.safetensors"), nights=day, seed=0, arm=ARM)))
    folder.rename(target)
    return target

def snapshot75(model, rows):
    target=OUT/"day75"
    if (target/"checkpoint.json").is_file():
        assert json.loads((target/"checkpoint.json").read_bytes())["day"]==75
        return
    assert json.loads((DEST/"checkpoint.json").read_bytes())["day"]==75
    with torch.random.fork_rng(devices=list(range(4))):
        exported=export(model,rows,75)
    import tempfile
    temp=Path(tempfile.mkdtemp(prefix=".day75-",dir=OUT))
    for name in ("last.pt","checkpoint.json","records.json","resume.json"):
        os.link(DEST/name,temp/name)
    shutil.copytree(exported,temp/"final",copy_function=os.link)
    temp.rename(target)

def run():
    global current_day, learners, timing, noise, dream_markers
    noise=ChatNoise(AutoTokenizer.from_pretrained('/model',local_files_only=True),OUT/'dialogues.json')
    dream_markers={}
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
        ("worker.py","daily_checkpoint.py","three_learners.py","replay_runtime.py","protocol.json","chat_noise.py","dialogues.json","clean-input-hashes.json")).encode()).hexdigest()
    checkpoint=DailyCheckpoint(DEST,signature)
    config=json.loads((OUT/"protocol.json").read_bytes())
    target_day = config["days"]
    if checkpoint.path.exists():
        restore_from=checkpoint
    else:
        parent = Path("/parent")
        source = parent / "last.pt"
        if sha(source) != config["parent_checkpoint_sha256"]:
            raise ValueError("Parent checkpoint digest differs from the recorded input")
        parent_state = torch.load(source, mmap=True, weights_only=True, map_location="cpu")
        restore_from = DailyCheckpoint(parent, parent_state["signature"])
        del parent_state
    store = G.Store(A["store"], A.get("protect", 2))
    refs = G.Store(A["ref_store"], fifo=True)
    uni = G.unigram_tables(dict(general=torch.cat([data["general"], data["samples"][:, :257]]), **data["train"]), A["vocab"])
    samples = data["samples"][:A["n_drift"]]
    stage("restoring")
    recs,learners.sequence,restored=restore_from.restore(replicas,store,refs)
    if restore_from is not checkpoint:
        assert restored["day"] in (38, 39, 54)
        assert learners.sequence == 388 * restored["day"]
        archived=json.loads(Path("/parent/checkpoint.json").read_bytes())
        assert restored["fingerprint"]==archived["fingerprint"]
    dump("resume.json",restored)
    dump("records.json",recs)
    if restored["day"]==75 and target_day>75:
        snapshot75(lm,data["val"]["code"])
    for field in ("schedule_of","kind_of"):
        A[field]=A[field]+A[field][1:39]
    clean_hashes=json.loads((OUT/"clean-input-hashes.json").read_bytes())
    for n in range(recs[-1]["night"] + 1, target_day + 1):
        cycle_day=n-38
        current_day = n
        cache.clear()
        counts.update(text=0, top32=0)
        timing.update(text=0., top32=0.)
        start = time.time()
        stage("night", day=n)
        with torch.no_grad():
            teacher.model.load_state_dict(e.model.state_dict(), strict=True)
        day = G.night_windows(data, A, cycle_day)
        assert sha_rows(day) == clean_hashes[str(n)], f"Different original text on day {n}"
        dream_markers.clear()
        record = G.train_day(e, orig, teacher, store, refs, A, day, n, replay, uni,
                             token_lp=token_lp, write=write, stats=stats, learn=learn)
        stage("evaluate", day=n)
        te = time.time()
        ev, em, dr, dm = G.evaluate(e, orig, data, A, samples, token_lp)
        assert len(ev) == 8 and all(math.isfinite(z["ce"]) for z in ev.values())
        assert counts == {"text":114, "top32":274 if replay else 0}
        assert noise.seen == 0 and dream_markers["rows"]==2048
        record.update(noise_rows_trained=noise.seen,dream_markers=dict(dream_markers),noise_probe=noise.probe(e))
        record.update(cycle_day=cycle_day,text_rows_sha256=hashlib.sha256(day.numpy().tobytes()).hexdigest(),eval=ev, eval_mix=em, drift=round(dr,5), drift_mix=round(dm,5), t_eval=time.time()-te,
                      wall_s=time.time()-start, start_epoch=start)
        recs.append(record)
        stage("saving_daily_checkpoint",day=n)
        saved=checkpoint.save(e,store,refs,recs,learners.sequence)
        dump("checkpoint.json",saved)
        dump("records.json",recs)
        if n==75 and target_day>75:
            snapshot75(lm,data["val"]["code"])
    cache.clear()
    if not (DEST/"final/verification.json").is_file():
        export(lm, data["val"]["code"],target_day)
    stage("completed", day=target_day)

if __name__ == "__main__":
    run()
