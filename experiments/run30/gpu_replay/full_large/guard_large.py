import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

ROOT = Path(os.environ.get("CL_PROJECT", Path.cwd())).resolve()
sys.path.insert(0,str(ROOT/"experiments/run30/gpu_replay"))
from guard import state, cpu_ticks, IMAGE, REFERENCE, MODEL

def main():
    out = Path(__file__).resolve().parent
    parser=argparse.ArgumentParser()
    parser.add_argument("mode")
    parser.add_argument("deadline",type=int)
    parser.add_argument("--feedback",action="store_true")
    args=parser.parse_args()
    mode,deadline=args.mode,args.deadline
    ceiling=.85 if args.feedback else .70
    entry="feedback_run.py" if args.feedback else "full_large.py"
    if args.feedback:
        from feedback_limits import check_start, pinned_deadline, remaining_forecast
        deadline = pinned_deadline(json.loads((out/"protocol.json").read_bytes()), deadline, now=time.time())
    old = cpu_ticks()
    time.sleep(2)
    old, s = state(old)
    physical = [int(i) for i in os.environ.get("CL_LARGE_GPUS", "0,3,1").split(",")]
    by_index = {c["index"]: c["uuid"] for c in s["cards"]}
    if len(set(physical)) != 3 or not set(physical) <= by_index.keys():
        raise ValueError("CL_LARGE_GPUS requires three distinct GPU indices")
    GPUS = [by_index[i] for i in physical]
    cards = [c for c in s["cards"] if c["uuid"] in GPUS]
    if args.feedback:
        check_start(cards)
    total_tdp=sum(c["tdp"] for c in s["cards"])
    projected_power=max(sum(c["tdp"] if c["uuid"] in active else c["power_w"] for c in s["cards"])/total_tdp for active in (GPUS[:2],GPUS[2:]))
    if (len(cards)!=3 or max(c["vram_mib"] for c in cards)>400 or
        max(c["util"] for c in cards)>5 or s["ram"]+15*1024**3/s["ram_total"]>ceiling or
        max(s["cpu"]+1.5/os.cpu_count(),s["gpu_busy"]+.5,projected_power)>ceiling):
        raise RuntimeError(f"Insufficient free resources: {s}")
    if mode=="matrix":
        forecast=json.loads((out/"matrix-forecast.json").read_bytes())
        estimate=remaining_forecast(out, forecast) if args.feedback else forecast["with_margin"]
        if estimate>=deadline-time.time(): raise RuntimeError("Matrix forecast exceeds remaining deadline")
    name = f"{out.name}-{mode}"
    cmd = ["docker","run","-d","--name",name,"--restart=no","--network=none",
        "--gpus",'"device='+",".join(GPUS)+'"',"-e","CUDA_VISIBLE_DEVICES="+",".join(GPUS),
        "--cpus","1.5","--memory","15g","--memory-swap","15g","--pids-limit","160",
        "--user",f"{os.getuid()}:{os.getgid()}","--shm-size=256m",
        "-e","HOME=/tmp","-e","HF_HOME=/tmp/hf","-e","HF_HUB_OFFLINE=1",
        "-e","OMP_NUM_THREADS=1","-e","MKL_NUM_THREADS=1","-e","OPENBLAS_NUM_THREADS=1",
        "-e","TOKENIZERS_PARALLELISM=false","-v",str(out)+":/out",
        "-v",str(ROOT)+":/repo:ro","-v",str(REFERENCE)+":/reference:ro","-v",str(MODEL.with_name("gpt2-large"))+":/model:ro",
        "-w","/out","--entrypoint","timeout",IMAGE,"--kill-after=5s",str(max(1,deadline-int(time.time())-10)),
        "python","-Bu","/out/"+entry,mode]
    marker=out/(".cooldown-"+mode)
    if marker.exists(): marker.unlink()
    for setting, archived, guest in (
        ("CL_MEDIUM_REPLAY", "cl08-medium-replay", "/medium-run"),
        ("CL_LARGE_MATRIX", "cl08-large-matrix", "/prior-large"),
    ):
        source = Path(os.environ.get(setting, ROOT / "runs" / archived)).resolve()
        if setting == "CL_LARGE_MATRIX" and not args.feedback:
            continue
        if not source.is_dir():
            raise ValueError(f"{setting} does not name an available run directory: {source}")
        cmd[2:2] = ["-v", f"{source}:{guest}:ro"]
    cid=sp.check_output(cmd,text=True).strip()
    start=time.time(); status="guard_failure"; code=1; paused=None; cooling=0.
    try:
        with (out/(mode+"-telemetry.jsonl")).open("a",buffering=1) as log:
            while True:
                time.sleep(2)
                old,s=state(old)
                print(json.dumps(s),file=log)
                own=[c for c in s["cards"] if c["uuid"] in GPUS]
                temp=max(c["temp"] for c in own)
                if (max(s[k] for k in ("cpu","ram","gpu_busy","gpu_power"))>ceiling or
                    max(c["vram_mib"]/c["vram_total"] for c in own)>ceiling or temp>=85 or time.time()>deadline-10):
                    status="resource_or_time_limit";break
                st=json.loads(sp.check_output(["docker","inspect","-f","{{json .State}}",cid],text=True,timeout=10))
                if not st["Running"]:
                    code=st["ExitCode"]; status="completed" if code==0 else "job_failed";break
                if paused is None and temp>=80:
                    marker.touch();paused=time.time()
                elif paused is not None and temp<=77:
                    marker.unlink(missing_ok=True);cooling+=time.time()-paused;paused=None
    finally:
        if paused is not None:
            marker.unlink(missing_ok=True);cooling+=time.time()-paused
        sp.run(["docker","stop","-t","2",cid],stdout=sp.DEVNULL)
        with (out/(mode+"-console.log")).open("wb") as f: sp.run(["docker","logs",cid],stdout=f,stderr=sp.STDOUT)
        (out/(mode+"-status.json")).write_text(json.dumps(dict(reason=status,code=code,start=start,end=time.time(),cooling=cooling,deadline=deadline,image=IMAGE,gpus=GPUS,node_ceiling=ceiling,pause_c=80,resume_c=77,stop_c=85),indent=2))
        sp.run(["docker","rm",cid],stdout=sp.DEVNULL)
    return code

if __name__=="__main__":
    with (ROOT/"runs/.continual-learning.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sys.exit(main())
