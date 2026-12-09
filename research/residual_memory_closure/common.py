"""Research receipts and finite resource allocation, one process per GPU job."""
import contextlib
import datetime
import json
import platform
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
import torch
from research.temporal_residual.data import ROOT,sha,read,write
from research.residual_autoresearch.record import OUT as PRIOR

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
MODELS=OUT/"models"
SRC=PRIOR/"sources.json"
SEEDS={337:42,719:7,1301:109}
BASE="b74a3e374def068f2d115e2444471a4916ecc20a"
for p in (OUT,MODELS,OUT/"legal",OUT/"controls",OUT/"oracle"):p.mkdir(parents=True,exist_ok=True)

def append(row):
    row["utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
    with (OUT/"ledger.jsonl").open("a") as f:f.write(json.dumps(row,allow_nan=False)+"\n")

def events():
    p=OUT/"ledger.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

@contextlib.contextmanager
def job(eid,parent,category,config,max_calls=0):
    rows=events();calls=sum(r.get("calls",0) for r in rows)
    if calls+max_calls>52000 or sum(r.get("seconds",0) for r in rows)>=6000:raise RuntimeError("Research budget exhausted")
    tag=eid+"@"+str(1+sum(r.get("name")==eid and r["event"]=="start" for r in rows))
    module=".".join(Path(sys.argv[0]).resolve().relative_to(ROOT).with_suffix("").parts)
    append(dict(id=tag,name=eid,event="start",category=category,parent=parent,config=config,sha=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),source=sha(SRC),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),python=platform.python_version(),command=shlex.join(["python","-m",module,*sys.argv[1:]])))
    t=time.monotonic();stat=dict(calls=0)
    remaining=6000-sum(r.get("seconds",0) for r in rows)
    def out_of_time(signum,frame):
        raise TimeoutError("Registered GPU job-wall budget exhausted")
    old=signal.signal(signal.SIGALRM,out_of_time)
    signal.setitimer(signal.ITIMER_REAL,remaining)
    try:
        yield stat
        torch.cuda.synchronize()
        assert stat["calls"]<=max_calls,(stat,max_calls)
    except BaseException as exc:
        append(dict(id=tag,event="end",decision="FAILED",error=repr(exc),seconds=time.monotonic()-t,**stat));raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old)
    append(dict(id=tag,event="end",seconds=time.monotonic()-t,**stat))

def save_model(net,name,seed,config):
    path=MODELS/(name+".pt")
    torch.save(dict(weights=net.state_dict(),config=config,seed=seed,simple_seed=SEEDS[seed],source_sha=sha(SRC)),path)
    return path

def ck_name(task,kind,seed,width):
    return f"{task}-{kind}-{seed}-w{width}"

def rel_mse(p,y):
    err=p-y
    return err.square().mean(),(err-err.mean(2,keepdim=True)).square().mean()

def objective(p,y):
    full,dynamic=rel_mse(p,y)
    return (.5*full+.5*dynamic)/.02**2

