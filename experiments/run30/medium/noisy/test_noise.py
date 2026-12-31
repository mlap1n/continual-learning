"""Exercise every real day and domain offline against the pinned source cache."""
from pathlib import Path
import json
import torch
from transformers import AutoTokenizer
from chat_noise import ChatNoise, digest
from replay_runtime import night_windows, spec_dict
root=Path("/reference/run30_gpt2medium")
settings=json.loads((root/"settings30.json").read_bytes())["A"]
data=torch.load(root/"data30_gpt2-medium_T256.pt",mmap=True,weights_only=True,map_location="cpu")
noise=ChatNoise(AutoTokenizer.from_pretrained("/model",local_files_only=True),"/out/dialogues.json")
counts={}
for day in range(39,77):
    cycle=day-38
    spec=spec_dict(settings["schedule_of"][cycle])
    x=night_windows(data,settings,cycle)
    before=digest(x)
    rng=torch.get_rng_state()
    y,a=noise.prepare(x,day,spec,settings["ref"])
    y2,a2=noise.prepare(x,day,spec,settings["ref"])
    assert torch.equal(y,y2) and a==a2 and digest(x)==before and torch.equal(rng,torch.get_rng_state())
    g=torch.Generator().manual_seed(1_000_003+7919*day)
    ref,train=torch.randperm(640,generator=g).split([32,608])
    assert torch.equal(x[ref],y[ref])
    for _ in range(3):
        for batch in y[train].split(16):
            noise.count_batch(batch)
    assert noise.seen==3*a["replaced"]
    if day in (51,52) or day>=66:
        assert torch.equal(x,y)
    elif day in (53,54,55):
        assert a["groups"]["german"]["replaced"]==0 and 0<a["replaced"]<61
    else:
        assert a["replaced"]==61
    counts[day]=a["replaced"]
print("PASS all 38 days",counts, "total noise windows",sum(counts.values()),flush=True)
