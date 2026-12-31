"""Launch one offline Docker workload and guard the host until exit."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
sys.path.insert(0,str(HERE.parents[0]))
from cpu_runner import IMAGE, MODEL, REFERENCE, cpu_ticks, memory, usage

GPU=None
MAX_SECONDS=12*3600
CPU=1.5
RAM=6*1024**3
COOL_AT=80
RESUME_AT=73
STOP_AT=85
FIELDS="index,uuid,utilization.gpu,memory.used,memory.total,power.draw,power.default_limit,temperature.gpu"
def state(old):
    new=cpu_ticks()
    mem,total=memory()
    output=subprocess.check_output(["nvidia-smi","--query-gpu="+FIELDS,"--format=csv,noheader,nounits"],text=True,timeout=6)
    cards=[]
    for line in output.splitlines():
        index,uuid,*vals=line.strip().split(", ")
        util,used,size,watts,tdp,temp=map(float,vals)
        cards.append(dict(index=int(index),uuid=uuid,util=util,vram_mib=used,vram_total=size,power_w=watts,tdp=tdp,temp=temp))
    if len(cards)!=4 or len({c["index"] for c in cards})!=4:
        raise ValueError("Unexpected device inventory")
    return new,dict(epoch=time.time(),cpu=usage(old,new),ram=mem/total,
        ram_total=total,gpu_busy=sum(c["util"] for c in cards)/400.,
        gpu_power=sum(c["power_w"] for c in cards)/sum(c["tdp"] for c in cards),
        cards=cards)

def pressure(s):
    if max(s["cpu"],s["ram"],s["gpu_busy"],s["gpu_power"])>.70: return "node_ceiling"
    own=next(c for c in s["cards"] if c["uuid"]==GPU)
    if own["vram_mib"]/own["vram_total"]>.70: return "vram_ceiling"
    if own["temp"]>=STOP_AT: return "temperature"
    return ""

def docker_args(name,out,mode,seconds,model_size,ram_limit):
    model_path = MODEL.with_name(f"gpt2-{model_size}")
    return ["docker","run","-d","--name",name,"--restart=no","--network=none","--gpus","device="+GPU,
        "--cpus",str(CPU),"--memory",str(ram_limit),"--memory-swap",str(ram_limit),"--pids-limit","128",
        "--user",f"{os.getuid()}:{os.getgid()}","--shm-size=256m",
        "-e","CL08_MODEL_SIZE="+model_size,"-e","HOME=/tmp","-e","HF_HOME=/tmp/hf","-e","HF_HUB_OFFLINE=1","-e","TRANSFORMERS_OFFLINE=1",
        "-e","OMP_NUM_THREADS=1","-e","MKL_NUM_THREADS=1","-e","OPENBLAS_NUM_THREADS=1",
        "-e","TOKENIZERS_PARALLELISM=false","-e","CUBLAS_WORKSPACE_CONFIG=:4096:8",
        "-v",str(HERE)+":/code:ro","-v",str(REFERENCE)+":/reference:ro","-v",str(model_path)+":/model:ro",
        "-v",str(out)+":/out","-w","/code","--entrypoint","timeout",IMAGE,
        "--signal=TERM","--kill-after=3s",str(seconds),"python","-B","-u","/code/experiment.py",mode]

def run(out,mode,model_size,deadline):
    global GPU
    selected = int(os.environ.get("CL_REPLAY_GPU", "3"))
    GPU = subprocess.check_output(
        ["nvidia-smi", "-i", str(selected), "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
    ).strip()
    ram_limit = 10*1024**3 if model_size == "xl" else RAM
    if mode != "calibrate":
        calibration = json.loads((out/"calibrate-status.json").read_bytes())
        if calibration["reason"] != "completed" or calibration["code"] != 0:
            raise RuntimeError("The GPU calibration must complete before training")
        if calibration.get("model_size", "medium") != model_size:
            raise RuntimeError("Calibration was performed on a different model")
        deadline = min(deadline, calibration["deadline"])
    old=cpu_ticks()
    time.sleep(2)
    old,first=state(old)
    own=next(c for c in first["cards"] if c["uuid"]==GPU)
    if (pressure(first) or first["cpu"]+CPU/os.cpu_count()>.70 or
        first["ram"]+ram_limit/first["ram_total"]>.70 or first["gpu_busy"]+.25>.70 or
        first["gpu_power"]+.25>.70 or own["vram_mib"]>500 or own["util"]>5):
        raise RuntimeError(f"Insufficient headroom: {first}")
    remain=int(deadline-time.time())-15
    if remain<120: raise RuntimeError("Deadline too close")
    if mode == "control":
        calibration = json.loads((out/"calibration.json").read_bytes())
        if 3.2*calibration["control_forecast_seconds"]+600 >= remain:
            raise RuntimeError("Measured reference-control cost with cooling margin exceeds remaining budget")
    if mode=="matrix":
        budget=json.loads((out/"calibration.json").read_bytes())
        cooling_test=json.loads((out/"cooling-test.json").read_bytes())
        if not cooling_test["resumed"]: raise RuntimeError("Cooling control has not been verified")
        if budget["conservative_seconds"]*2>=remain: raise RuntimeError(f"Forecast including cooling exceeds remaining budget: {budget}")
        for path in out.glob("*-s[01]-*"):
            if not (path/"result.json").is_file() or not (path/"final").is_dir():
                raise RuntimeError(f"Unfinished directory must be archived before retry: {path}")
    name=out.name+"-"+mode
    args=docker_args(name,out,mode,remain,model_size,ram_limit)
    cid=subprocess.check_output(args,text=True,timeout=90).strip()
    start=time.time(); code=1; reason="guard_exception"
    paused_at=None; cooling_total=0.; pauses=0
    peaks=dict.fromkeys(("cpu","ram","gpu_busy","gpu_power","active_util","active_vram_mib","active_temp","active_watts"),0.)
    try:
        with (out/(mode+"-telemetry.jsonl")).open("a",buffering=1) as log:
            while True:
                time.sleep(2)
                old,s=state(old)
                own=next(c for c in s["cards"] if c["uuid"]==GPU)
                for k,v in dict(cpu=s["cpu"],ram=s["ram"],gpu_busy=s["gpu_busy"],gpu_power=s["gpu_power"],
                    active_util=own["util"],active_vram_mib=own["vram_mib"],active_temp=own["temp"],
                    active_watts=own["power_w"]).items(): peaks[k]=max(peaks[k],v)
                s["cooling_paused"]=paused_at is not None
                print(json.dumps(s),file=log)
                violation=pressure(s)
                if violation:
                    reason=violation; break
                if time.time()>=deadline-8:
                    reason="deadline";break
                st=json.loads(subprocess.check_output(["docker","inspect","-f","{{json .State}}",cid],text=True,timeout=10))
                if not st["Running"]:
                    code=st["ExitCode"];reason="completed" if code==0 else "container_failed";break
                if paused_at is None and own["temp"]>=COOL_AT:
                    subprocess.run(["docker","pause",cid],check=True,timeout=12,stdout=subprocess.DEVNULL)
                    paused_at=time.time(); pauses+=1
                elif paused_at is not None:
                    if own["temp"]<=RESUME_AT:
                        subprocess.run(["docker","unpause",cid],check=True,timeout=12,stdout=subprocess.DEVNULL)
                        cooling_total+=time.time()-paused_at; paused_at=None
                    elif time.time()-paused_at>240:
                        reason="cooling_timeout";break
    finally:
        if paused_at is not None:
            cooling_total+=time.time()-paused_at
            subprocess.run(["docker","unpause",cid],timeout=12,stdout=subprocess.DEVNULL,check=False)
        subprocess.run(["docker","stop","-t","2",cid],stdout=subprocess.DEVNULL,timeout=15)
        with (out/(mode+"-console.log")).open("wb") as f:
            subprocess.run(["docker","logs",cid],stdout=f,stderr=subprocess.STDOUT,timeout=25)
        (out/(mode+"-status.json")).write_text(json.dumps(dict(reason=reason,code=code,start=start,end=time.time(),
             deadline=deadline,model_size=model_size,temperature_thresholds=dict(pause=COOL_AT,resume=RESUME_AT,stop=STOP_AT),cooling_seconds=cooling_total,cooling_pauses=pauses,peaks=peaks,image=IMAGE,gpu=GPU,container=cid,command=args),indent=2))
        subprocess.run(["docker","rm",cid],stdout=subprocess.DEVNULL,timeout=15)
    return code

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["calibrate","matrix","control"])
    p.add_argument("out",type=Path)
    p.add_argument("--model-size",choices=["medium","xl"],default="medium")
    p.add_argument("--deadline-epoch",type=int)
    a=p.parse_args()
    latest = int(time.time()) + MAX_SECONDS
    deadline = min(a.deadline_epoch or latest, latest)
    with (PROJECT/"runs/.continual-learning.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        raise SystemExit(run(a.out.resolve(),a.mode,a.model_size,deadline))
