from pathlib import Path
import tempfile
from unittest.mock import patch
import torch
import replay_runtime as G
from daily_checkpoint import DailyCheckpoint

def expert():
    e=G.Expert(torch.nn.Linear(8,5))
    e.base_lr=.001
    e.opt=torch.optim.Adam(e.params(),lr=e.base_lr,foreach=False)
    return e

def step(e,x):
    e.opt.zero_grad()
    e.model(x).square().mean().backward()
    e.opt.step()

torch.manual_seed(7)
with tempfile.TemporaryDirectory() as tmp:
    c=DailyCheckpoint(tmp,"fake")
    e=expert()
    x=torch.randn(4,8)
    step(e,x)
    e.nights=1
    store,refs=G.Store(8),G.Store(8,fifo=True)
    store.add(torch.arange(6).view(1,6),[0],"test",1,[.5],[.6])
    records=[dict(night=0),dict(night=1)]
    c.save(e,store,refs,records,388)
    copies=[expert() for _ in range(3)]
    copies_store=G.Store(8)
    r,k,_=c.restore(copies,copies_store,refs)
    assert r==records and k==388 and len(copies_store)==1
    step(e,x)
    for cp in copies:
        step(cp,x)
        assert all(torch.equal(a,b) for a,b in zip(e.params(),cp.params()))
    e.nights=2
    records.append(dict(night=2))
    with patch('daily_checkpoint.os.replace',side_effect=OSError("interrupted publication")):
        try: c.save(e,store,refs,records,776)
        except OSError: pass
        else: raise RuntimeError("fault injection failed")
    assert c.restore(copies,store,refs)[2]["day"]==1
    c.save(e,store,refs,records,776)
    assert c.restore(copies,store,refs)[2]["day"]==2
    assert [p.name for p in Path(tmp).iterdir()]==["last.pt"]
print("PASS: atomic overwrite, interrupted write preserves last day, identical next Adam updates on three restored replicas")
