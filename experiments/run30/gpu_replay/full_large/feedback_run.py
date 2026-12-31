"""CL-08 full-weight comparison of real, fixed-generator and rolling-generator replay."""
import gc
import hashlib
import json
import math
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from feedback_metrics import next_token_kl, phase_one_parity, prepare_teacher
from full_large import BASE, KW, OUT, REPO, WEIGHT_SHA, AutoModelForCausalLM, cool, dump, init, logits, model_at, sha, stamped, synth, train_step
from matrix_full import DOMAINS, ORDERS, average, export, grams, selection, sources, stream
from offload_adam import OffloadAdam

ARMS = ("real", "fixed", "rolling")
EXTERNAL = ("dutch", "french", "web", "c4", "pile")
POSITIONS = tuple(range(15, 256, 32))
RATE = 3e-5
PARENT = Path("/prior-large")


def load_json(path):
    return json.loads(path.read_bytes())


@torch.inference_mode()
def signature(model):
    """Fingerprint sampled coordinates across all unique parameter tensors."""
    digest = hashlib.sha256()
    by_device = {}
    for name, p in model.named_parameters():
        digest.update(name.encode())
        v = p.flatten()
        by_device.setdefault(p.device, []).append(torch.stack([v[0], v[v.numel()//2], v[-1]]))
    for parts in by_device.values():
        digest.update(torch.stack(parts).cpu().numpy().tobytes())
    return digest.hexdigest()


@torch.inference_mode()
def evaluate(model, valid, reference=None):
    nll, drift, cached = {}, {}, {}
    for domain, rows in valid.items():
        scores, kls, logprobs = [], [], []
        for offset in range(0, len(rows), 2):
            start = time.monotonic()
            batch = rows[offset:offset+2]
            z = logits(model, batch[:, :-1])
            targets = batch[:, 1:].to(z.device)
            token_loss = F.cross_entropy(z.flatten(0, 1), targets.reshape(-1), reduction="none")
            scores.extend(token_loss.reshape(len(batch), -1).mean(1).cpu().tolist())
            selected = z[:, POSITIONS, :].log_softmax(-1)
            if reference is None:
                logprobs.append(selected.cpu())
            else:
                ref = reference[domain][offset:offset+len(batch)].to(z.device)
                values = next_token_kl(ref, selected).cpu().tolist()
                if not all(math.isfinite(x) and x >= -1e-5 for x in values):
                    raise ValueError(f"Invalid KL on {domain}: {values}")
                kls.extend(values)
            del z, token_loss, selected
            time.sleep(min(.05, .4*(time.monotonic()-start)))
        if not all(map(math.isfinite, scores)):
            raise ValueError(f"Nonfinite NLL on {domain}")
        nll[domain] = scores
        if reference is None:
            cached[domain] = torch.cat(logprobs)
        else:
            drift[domain] = kls
    return nll, drift, cached


def frozen_generator():
    return AutoModelForCausalLM.from_pretrained(BASE, device_map={"": 2}, **KW).eval().requires_grad_(False)


def baseline(valid, initial):
    (scores, _, cache), seconds = stamped(evaluate, initial, valid)
    old = load_json(PARENT/"baseline.json")
    if old["model_sha256"] != WEIGHT_SHA or old["validation"] != load_json(OUT/"selection.json")["validation"]:
        raise ValueError("Archived baseline has different weights or windows")
    error = max(abs(x-y) for d in valid for x,y in zip(scores[d], old["per_window"][d]))
    if error > 1e-4:
        raise ValueError(f"Baseline NLL disagrees with archive: {error}")
    dump("baseline.json", dict(nll=average(scores), per_window=scores, positions=POSITIONS,
                                previous_baseline_error=error, model_sha256=WEIGHT_SHA, seconds=seconds))
    return average(scores), cache


def replay_row(arm, teacher, rows, src, seed, validation_grams):
    source = rows[src]
    if arm == "real":
        return source, 0.
    extra, seconds = stamped(synth, teacher, source[:16][None], 49, 4000+seed*100000+src, 40)
    row = extra[0]
    if not torch.equal(row[:16], source[:16]) or not validation_grams.isdisjoint(grams(row)):
        raise ValueError("Invalid generated replay window")
    return row, seconds


def calibrate(data, plan, valid, reference, validation_grams):
    # Reuse a previous trained final for these disposable hardware and metric tests.
    previous = PARENT/"original-s0-real-replay"
    old = load_json(previous/"result.json")
    if sha(previous/"final/model.safetensors") != old["export"]["model_sha256"]:
        raise ValueError("Calibration checkpoint does not match archived digest")
    model, load_time = stamped(model_at, previous/"final")
    teacher = frozen_generator()
    original_teacher = signature(teacher)
    _, refresh_time = stamped(prepare_teacher, teacher, model, "rolling", 1)
    if signature(teacher) != signature(model) or signature(teacher) == original_teacher:
        raise ValueError("Failed to refresh teacher from trained checkpoint")
    (per, kl, _), eval_time = stamped(evaluate, model, valid, reference)
    old_scores = old["phases"][-1]["per_window"]
    error = max(abs(x-y) for d in valid for x,y in zip(per[d],old_scores[d]))
    if error > 1e-4 or min(average(kl).values()) <= 0:
        raise ValueError("Calibration checkpoint NLL or KL failed")
    opt = OffloadAdam(model.parameters(), "cuda:0", lr=RATE)
    rows,_ = stream(data,plan,0,"original")
    steps, generation = [], []
    for pos in range(0,32,8):
        src = sources(len(rows),0)[pos+7]
        extra, sec = replay_row("rolling",teacher,rows,src,0,validation_grams)
        generation.append(sec)
        _, sec = stamped(train_step,model,opt,torch.cat([rows[pos:pos+8],extra[None]]),None,pos==0)
        steps.append(sec)
    del opt,teacher
    with tempfile.TemporaryDirectory(dir=OUT,prefix="calibration-") as tmp:
        _, export_time = stamped(export,model,Path(tmp),valid["code"][:2])
    raw = 12*(load_time+40*max(steps)+5*eval_time+export_time)+320*max(generation)+16*refresh_time
    old_matrix = load_json(PARENT/"wall-time-and-load.json")["matrix_seconds"]
    forecast = max(raw*2,old_matrix*2.5)+600
    dump("matrix-forecast.json", dict(raw=raw,with_margin=forecast,text_steps_s=steps,
         generation_s=generation,eval_s=eval_time,export_s=export_time,refresh_s=refresh_time,
         previous_checkpoint_sha=old["export"]["model_sha256"],previous_nll_error=error,
         previous_kl=average(kl),previous_matrix_seconds=old_matrix))
    print("Calibration complete; conservative matrix forecast seconds",round(forecast),flush=True)


def run_case(data, plan, valid, base, reference, validation_grams, seed, order, arm):
    name = f"{order}-s{seed}-{arm}"
    path = OUT/name
    protocol_sha = sha(OUT/"protocol.json")
    if path.exists():
        r = load_json(path/"result.json")
        if (r["protocol_sha256"] != protocol_sha or (r["seed"],r["order"],r["arm"]) != (seed,order,arm)
                or len(r["phases"]) != 5 or sha(path/"final/model.safetensors") != r["export"]["model_sha256"]):
            raise ValueError(f"Resume integrity check failed for {name}")
        return
    path.mkdir()
    t = time.monotonic()
    model, load_s = stamped(model_at)
    opt = OffloadAdam(model.parameters(),"cuda:0",lr=RATE)
    teacher = None
    if arm in ("fixed","rolling"):
        teacher, seconds = stamped(frozen_generator)
        load_s += seconds
    start_signature = signature(model)
    rows, labels = stream(data,plan,seed,order)
    selected = sources(len(rows),seed)
    phases, steps, generations, evals, refreshes = [], [], [], [], []
    for phase, domain in enumerate(labels):
        teacher_signature = None
        if teacher is not None:
            _, seconds = stamped(prepare_teacher,teacher,model,arm,phase)
            refreshes.append(seconds)
            teacher_signature = signature(teacher)
            required = start_signature if arm == "fixed" or phase == 0 else phases[-1]["end_signature"]
            if teacher_signature != required:
                raise ValueError(f"Wrong teacher at {name}, phase {phase+1}")
        ids, generated, losses = [], [], []
        for pos in range(64*phase,64*(phase+1),8):
            src = selected[pos+7]
            assert src < pos+7
            ids.append(src)
            extra, seconds = replay_row(arm,teacher,rows,src,seed,validation_grams)
            if teacher is not None:
                generated.append(extra.tolist())
                generations.append(seconds)
            loss, seconds = stamped(train_step,model,opt,torch.cat([rows[pos:pos+8],extra[None]]),None,pos==0)
            steps.append(seconds)
            losses.append(loss)
        (per, kls, _), seconds = stamped(evaluate,model,valid,reference)
        evals.append(seconds)
        metrics = average(per)
        record = dict(phase=phase+1,domain=domain,source_ids=ids,generated=generated,step_losses=losses,
            nll=metrics, per_window=per, kl=average(kls), kl_per_window=kls,
            delta_base={d:metrics[d]-base[d] for d in valid},
            current_domain_gain=(phases[-1]["nll"] if phases else base)[domain]-metrics[domain],
            teacher_signature=teacher_signature, end_signature=signature(model))
        if teacher is not None and signature(teacher) != teacher_signature:
            raise ValueError("Teacher mutated within the phase")
        phases.append(record)
        dump(name+"/phases.json",phases)
        if arm=="rolling" and phase==0:
            fixed=load_json(OUT/f"{order}-s{seed}-fixed"/"phases.json")[0]
            dump(name+"/phase-one-parity.json",phase_one_parity(fixed,record))
        print(name,"phase",phase+1,flush=True)
    del teacher,opt
    stage=path/"export.pending"
    info, export_s = stamped(export,model,stage,valid["code"][:2])
    stage.rename(path/"final")
    dump(name+"/result.json",dict(seed=seed,order=order,arm=arm,protocol_sha256=protocol_sha,
        initial_signature=start_signature,updates=len(steps),trained_target_tokens=40*9*64,
        phases=phases,base=base,export=info,step_seconds=steps,generation_seconds=generations,
        wall_seconds=time.monotonic()-t,timing_seconds=dict(load=load_s,training=sum(steps),
        generation=sum(generations),evaluation=sum(evals),teacher_refresh=sum(refreshes),export_verify=export_s)))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print("completed",name,flush=True)


def main():
    data = init()
    plan,valid = selection(data)
    initial = model_at()
    base, reference = baseline(valid,initial)
    del initial
    gc.collect()
    torch.cuda.empty_cache()
    validation_grams = set().union(*(set(grams(x)) for rows in valid.values() for x in rows))
    if sys.argv[1]=="preflight":
        calibrate(data,plan,valid,reference,validation_grams)
    elif sys.argv[1]=="matrix":
        for seed in (0,1):
            for order in ORDERS:
                for arm in ARMS:
                    run_case(data,plan,valid,base,reference,validation_grams,seed,order,arm)
    else:
        raise ValueError(sys.argv[1])

if __name__=="__main__":
    main()
