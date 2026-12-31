"""Build archive and independent document samples before reading model scores."""
import gzip
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import random

import pyarrow.parquet as pq
import torch

from route_probe import overlap_filter, shingles, train_stream

DOMAINS=("code","german","dutch","pubmed","french","web","c4","pile")
INPUT=Path("/snapshot")
EXTERNAL=Path("/external")
WIDTH=257
MAX_WINDOWS=512

def stable_order(name,ident):
    return int.from_bytes(sha256(f"run30-audit-v1:{name}:{ident}".encode()).digest()[:8],"big")

def parquet_text(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64,columns=["text"]):
        yield from batch.column(0).to_pylist()

def jsonl(lines):
    return map(json.loads,lines)

def articles(path):
    text, current = [],None
    for line in parquet_text(path):
        fields=line.strip().split()
        heading=(len(fields)>=3 and fields[0]==fields[-1]=="=" and fields[1]!="=" and fields[-2]!="=")
        if heading:
            if current is not None:
                yield current,"".join(text)
            current=line.strip()
            text=[]
        elif current is not None:
            text.append(line)
    if current is not None:
        yield current,"".join(text)

def newsources(name):
    if name=="web":
        for tag,path in (("validation",EXTERNAL/"web.parquet"),("test",INPUT/"web-test.parquet")):
            for title,text in articles(path):
                yield f"{tag}:{title}",title,text
    elif name=="c4":
        with gzip.open(EXTERNAL/"c4.json.gz","rt",encoding="utf-8") as file:
            for i,row in enumerate(islice(jsonl(file),1000,21000,8)):
                yield str(i),row["url"],row["text"]
    elif name=="pile":
        for i,text in enumerate(islice(parquet_text(EXTERNAL/"pile.parquet"),512,None,4)):
            yield str(i),str(i),text
    else:
        with (INPUT/f"{name}.jsonl").open(encoding="utf-8") as file:
            for row in jsonl(file):
                yield row["id"],row["group"] or row["id"],row["text"]

def candidates(name,tokenizer):
    documents=sorted(newsources(name),key=lambda d:stable_order(name,d[0]))
    rows,groups,ids=[],[],[]
    for ident,group,text in documents:
        if len(text)<WIDTH:
            continue
        tokens=tokenizer.encode(text[:48000],add_special_tokens=False,verbose=False)
        if len(tokens)<WIDTH:
            continue
        rng=random.Random(stable_order(name,ident))
        if name=="web":
            starts=rng.sample(range(len(tokens)//WIDTH),min(6,len(tokens)//WIDTH))
            starts=[i*WIDTH for i in starts]
        else:
            starts=[rng.randrange(len(tokens)-WIDTH+1)]
        for start in starts:
            rows.append(tokens[start:start+WIDTH])
            groups.append(group)
            ids.append(f"{ident}#{start}")
        if len(rows)>=1600:
            break
    return torch.tensor(rows,dtype=torch.int32),groups,ids,len(documents)

def fresh(data,train,tokenizer):
    pool={name:candidates(name,tokenizer) for name in DOMAINS}
    _,clean_train=overlap_filter(train,{name:x[0] for name,x in pool.items()})
    _,clean_archive=overlap_filter(torch.cat([data["val"][d] for d in DOMAINS]),
                                  {name:x[0] for name,x in pool.items()})
    selected, info={},{}
    seen=set()
    for name,(rows,groups,ids,docs) in pool.items():
        picked=[]
        seen_group=set()
        enough=MAX_WINDOWS if name!="web" else 768
        for i in (clean_train[name]&clean_archive[name]).nonzero().flatten().tolist():
            if name!="web" and groups[i] in seen_group:
                continue
            keys=set(shingles(rows[i]))
            if not seen.isdisjoint(keys):
                continue
            seen.update(keys)
            seen_group.add(groups[i])
            picked.append(i)
            if len(picked)>=enough:
                break
        if not picked:
            raise ValueError(f"No independent holdout windows for {name}")
        x=rows[picked]
        selected[name]=dict(rows=x,groups=[groups[i] for i in picked],ids=[ids[i] for i in picked])
        info[name]=dict(windows=len(picked),clusters=len(seen_group),source_documents=docs,
            candidate_windows=len(rows),train_overlap=int((~clean_train[name]).sum()),
            archive_overlap=int((~clean_archive[name]).sum()),
            sha256=sha256(x.contiguous().numpy().tobytes()).hexdigest())
        print(name,info[name],flush=True)
    return selected,info

def build(data,cfg,tokenizer):
    train,_=train_stream(data,cfg,seed=0)
    assert len(train)==38*608
    archive={d:data["val"][d][:128].to(torch.int32) for d in DOMAINS}
    assert all(rows.shape==(128,WIDTH) for rows in archive.values())
    _,clean=overlap_filter(train,archive)
    seen=set()
    for name,rows in archive.items():
        keep=[]
        for i in clean[name].nonzero().flatten().tolist():
            k=set(shingles(rows[i]))
            if seen.isdisjoint(k):
                keep.append(i)
                seen.update(k)
        yield name,rows,clean[name],keep
    yield fresh(data,train,tokenizer)
