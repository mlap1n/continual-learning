import json
import time
import torch
from full_large import OUT,BASE,KW,REPO,AutoModelForCausalLM,eval_rows,stamped,train_step,dump
from offload_adam import OffloadAdam
from matrix_full import selection,sweep,stream,average

def measure(data):
    plan,valid=selection(data)
    rows,_=stream(data,plan,0,"original")
    model=AutoModelForCausalLM.from_pretrained(BASE,device_map={"":1},**KW).eval()
    opt=OffloadAdam(model.parameters(),"cuda:0")
    steps=[]
    t=time.monotonic()
    for pos in range(0,64,8):
        v,s=stamped(train_step,model,opt,torch.cat([rows[pos:pos+8],rows[pos+7:pos+8]]),None,pos==0)
        steps.append(s)
        print("offload step",pos//8+1,v,round(s,3),flush=True)
    per,secs=stamped(sweep,model,valid)
    phase=json.loads((OUT/"original-s0-repeat-current/phases.json").read_bytes())[0]
    diff={d:max(abs(x-y) for x,y in zip(per[d],phase["per_window"][d])) for d in valid}
    dump("layout-timing.json",dict(steps=steps,evaluation_s=secs,phase_s=time.monotonic()-t,all_window_max_abs_delta=diff,
         peak_reserved_mib=[torch.cuda.max_memory_reserved(i)/2**20 for i in range(3)]))
    print("full phase differential",diff,flush=True)
