"""Measure causal mixtures on the archive and the independently held-out text."""
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
import copy

import torch
from torch.nn import functional as F

from adaptive_router import mixture_logp
from block_lora import SHARED, branch, features, logits
from fixed_core import DOMAINS, PREFIX


def token_logp(model, tokens, route):
    out = logits(model, tokens[:, :-1], route)[0]
    return -F.cross_entropy(out.transpose(1,2), tokens[:,1:], reduction="none").cpu()


@torch.no_grad()
def expert_scores(model, adapters, rows, initial=False):
    for part in rows.split(4):
        x=part.to(model.device,dtype=torch.long)
        h=features(model,part)
        base=token_logp(model,x,())
        if initial:
            yield h,base.unsqueeze(1).expand(-1,SHARED,-1),base,base
            continue
        shared=token_logp(model,x,((adapters[SHARED],False),))
        experts=torch.stack([token_logp(model,x,branch(adapters[SHARED],a))
                             for a in adapters[:SHARED]],dim=1)
        yield h,experts,base,shared


def run_devices(exp, jobs, func):
    models=[exp.model,*exp.generators]
    initial=not bool(exp.opt.state)
    snapshot=exp.head.snapshots() if not initial else None

    def work(index):
        model=models[index]
        adapters=copy.deepcopy(snapshot).to(model.device) if snapshot is not None else None
        return [func(model,adapters,job,initial) for job in jobs[index::len(models)]]

    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        return [value for part in pool.map(work,range(len(models))) for value in part]


def fit_cost_router(exp):
    rows=exp.router.replay_windows()
    def losses(model,adapters,rows,initial):
        return [(h,-pred[:,:,63:].mean(-1))
                for h,pred,_,_ in expert_scores(model,adapters,rows,initial)]
    scores=run_devices(exp,list(rows.split(40)),losses)
    pairs=[p for group in scores for p in group]
    exp.router.fit(torch.cat([p[0] for p in pairs]),torch.cat([p[1] for p in pairs]))


@torch.no_grad()
def score_set(model,adapters,router,domain,rows,initial):
    target=DOMAINS.index(domain) if domain in DOMAINS else None
    metrics={}
    votes=torch.zeros(SHARED,dtype=torch.long)
    weights=torch.zeros((2,SHARED),dtype=torch.float64)
    correct=0

    def record(key,value):
        metrics.setdefault(key,[]).append(value.double().cpu())

    for h,logp,base,shared in expert_scores(model,adapters,rows,initial):
        if target is not None:
            correct+=int((router.domain.choose(h)==target).sum())
            record("oracle_ce",-logp[:,target].mean(1))
            record("oracle_suffix",-logp[:,target,PREFIX-1:].mean(1))
        record("base_ce",-base.mean(1))
        record("shared_ce",-shared.mean(1))
        record("best_suffix",-logp[:,:,PREFIX-1:].mean(2).max(1).values)
        for k,name in ((1,"top1"),(2,"routed"),(3,"top3")):
            rank,log_weights=router.choose(h,k)
            tail=mixture_logp(logp[:,:,PREFIX-1:],rank,log_weights)
            whole=torch.cat((shared[:,:PREFIX-1],tail),dim=1)
            record(f"{name}_ce",-whole.mean(1))
            record(f"{name}_suffix",-tail.mean(1))
            if k==2:
                votes+=rank[:,0].bincount(minlength=SHARED)
            if k in (2,3):
                weights[k-2].scatter_add_(0,rank.flatten(),log_weights.exp().flatten())
    result={k:float(torch.cat(v).mean()) for k,v in metrics.items()}
    result["route_counts"]={str(i):count for i,count in enumerate(votes.tolist())}
    result["top2_weighted_calls"],result["top3_weighted_calls"]=weights.tolist()
    if target is not None:
        result["route_accuracy"]=int(votes[target])/len(rows)
        result["domain_head_accuracy"]=correct/len(rows)
    return domain,result


@torch.no_grad()
def drift(model,adapters,router,rows,initial):
    if initial:
        return (0.,len(rows)*(rows.shape[1]-1))
    value=0.
    total=0
    edge=PREFIX-1
    for part in rows.split(1):
        ids=part[:,:-1].to(model.device,dtype=torch.long)
        rank,weight=router.choose(features(model,part),2)
        base=logits(model,ids)[0].log_softmax(-1)
        prefix=logits(model,ids[:,:edge],((adapters[SHARED],False),))[0].log_softmax(-1)
        tails=[]
        for j,w in zip(rank[0].tolist(),weight[0]):
            cand=logits(model,ids,branch(adapters[SHARED],adapters[j]))[0][:,edge:]
            tails.append(cand.log_softmax(-1)+w.to(cand))
        target=torch.cat((prefix,torch.logaddexp(*tails)),dim=1)
        value+=float((base.exp()*(base-target)).sum())
        total+=ids.numel()
    return value,total


def evaluate_adaptive(exp,windows=None):
    begin=monotonic()
    data=exp.data["val"] if windows is None else windows
    jobs=[(d,r[:exp.val_n] if windows is None else r) for d,r in data.items()]
    def score(model,adapters,job,initial):
        name,rows=job
        return score_set(model,adapters,exp.router,name,rows,initial)
    sets=dict(run_devices(exp,jobs,score))
    result=dict(sets={k:sets[k] for k in data})
    if windows is None:
        samples=exp.data["samples"][:exp.drift_n,:257]
        kl=run_devices(exp,list(samples.split(16)),
            lambda m,a,r,i:drift(m,a,exp.router,r,i))
        result["kl_to_initial"]=sum(x[0] for x in kl)/sum(x[1] for x in kl)
    return dict(**result,eval_s=monotonic()-begin)
