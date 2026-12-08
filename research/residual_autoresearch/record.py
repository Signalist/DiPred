"""Append real experiment events, preserving the exact parent, environment and resource usage."""
import contextlib
import datetime
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
import torch
from research.temporal_residual.data import ROOT,sha,read,write

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
MODELS=OUT/"models"
CACHE=ROOT/".cache/residual_ar"
for folder in (OUT,MODELS,CACHE,OUT/"oracle",OUT/"legal"): folder.mkdir(parents=True,exist_ok=True)
SEEDS={271:42,811:7,1601:109}
BASE="8493ce16fab31be92a30a4fa8d49eccd21db5641"


def append(row):
    row["utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
    with (OUT/"ledger.jsonl").open("a") as f: f.write(json.dumps(row,allow_nan=False)+"\n")


@contextlib.contextmanager
def experiment(eid,parent,hypothesis,config):
    events=[json.loads(l) for l in (OUT/"ledger.jsonl").read_text().splitlines()] if (OUT/"ledger.jsonl").exists() else []
    used=sum(x.get("seconds",0) for x in events)
    calls=sum(x.get("calls",0) for x in events)
    if used>=6000 or calls>=45000: raise RuntimeError("Registered research budget reached")
    attempt=1+sum(r["id"].split("@")[0]==eid and r["event"]=="start" for r in events)
    tag=f"{eid}@{attempt}"
    cmd="python -m "+sys.argv[0].split("research/")[-1].replace("/",".").replace(".py","")+" "+" ".join(sys.argv[1:])
    row=dict(id=tag,event="start",parent=parent,hypothesis=hypothesis,config=config,
        sha=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        command=cmd.replace("python -m residual_autoresearch","python -m research.residual_autoresearch"),
        torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
        python=platform.python_version(),data=sha(OUT/"sources.json"),start_weights=config.get("start_weights","seeded fresh head plus fixed dependencies"))
    append(row); tic=time.perf_counter(); stat={"calls":0}
    try:
        yield stat
        torch.cuda.synchronize()
    except BaseException as err:
        append(dict(id=tag,event="finish",decision="FAILED",error=repr(err),seconds=time.perf_counter()-tic,**stat))
        raise
    append(dict(id=tag,event="finish",seconds=time.perf_counter()-tic,**stat))


def sources():
    from research.temporal_residual.data import OUT as prev,CACHE as caches
    from research.observable_dynamics.common import OUT as obs
    from research.temporal_residual.evaluation import origins
    files={}
    for role in ("fit","validation","calibration","test","cylinder"):
        manifest=prev/f"source-{role}.json";m=read(manifest)
        h=sha(caches/f"{role}.pt")
        if "cache" in m: assert h==m["cache"]
        files[role]=dict(source=sha(manifest),cache=h,ids=sorted(set(r["file"] for r in m["cases"])),
                         long=origins(role))
    write(OUT/"sources.json",dict(base=BASE,source=files,old_lock=sha(obs/"freeze.json"),
        evaluator_sha=sha(obs.parent/"score.py"),native=sha(ROOT/"reliability/checkpoints/current.pt"),
        dependencies=read(obs/"freeze.json")["files"],exposure="test foil12 and controlled numerical cylinder7 all previously scored. No new external trajectories. No outcomes opened for current selection."))


if __name__=="__main__": sources()
