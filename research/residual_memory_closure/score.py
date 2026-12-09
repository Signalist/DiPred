"""Frozen physical scorer, preserving clones and deferring all free-episode target loads."""
import argparse
import time
import numpy as np
import torch
from research.temporal_residual.data import panel
from research.temporal_residual.evaluation import origins,load_block,fingerprint
from research.observable_dynamics.score import FRAMES,WINDOWS,measures
from .common import MODELS,OUT,SRC,SEEDS,job,ck_name,sha
from .deploy import Predictor

def archive(role,task,name,mode="normal"):
    return OUT/"legal"/f"{role}_{task}_{name}_{mode}.npz"

@torch.inference_mode()
def run(role,task,name,seed,mode="normal"):
    if role in ("test","cylinder"):
        from .lock import verify
        if name not in verify()["allowed"][task] or mode!="normal":raise ValueError((name,mode))
    elif role not in ("validation","calibration"):raise ValueError(role)
    dest=archive(role,task,name,mode)
    if dest.exists():return
    weight=sha(MODELS/(name+".pt"));count=1 if task=="short" else 9
    with job(dest.stem,name,"score",dict(seed=seed,role=role,task=task,mode=mode,weight=weight),0 if task=="short" else 30) as stat:
        net=Predictor(task,name,seed,mode)
        if task=="short":h,b,y,meta=panel(role)
        else:meta=origins(role)
        fs=[];ws=[];receipts=[];seconds=0.
        for i in range(0,len(meta),8):
            ids=meta[i:i+8];net.reset(h[i:i+8] if task=="short" else load_block(ids,0))
            frames=[];windows=[];issued=[]
            for j in range(count):
                hin=fingerprint(net.h);torch.cuda.synchronize();tic=time.perf_counter()
                pred=net.issue(b[i:i+8] if task=="short" else None);torch.cuda.synchronize();seconds+=time.perf_counter()-tic
                receipts.append((i,j,hin,fingerprint(pred)))
                if task=="unobserved":issued.append(pred);continue
                f,w=net.score_and_reveal(load_block(ids,j+1)) if task=="lttta" else measures(pred,y[i:i+8])
                frames.append(f);windows.append(w)
            for j,p in enumerate(issued):
                f,w=measures(p,load_block(ids,j+1));frames.append(f);windows.append(w)
            fs.append(np.stack(frames,1));ws.append(np.stack(windows,1))
        np.savez_compressed(dest,frame=np.concatenate(fs),window=np.concatenate(ws),receipts=receipts,
            frame_keys=FRAMES,window_keys=WINDOWS,files=[r["file"] for r in meta],starts=[r["start"] for r in meta],
            calls=net.native.calls,seconds=seconds,weight_sha=weight,sources=sha(SRC))
        stat.update(result="legal/"+dest.name,calls=net.native.calls,sha256=sha(dest))
        print(dest.stem,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("role");ap.add_argument("task");ap.add_argument("family");ap.add_argument("--kinds",nargs="+",required=True)
    ap.add_argument("--seeds",nargs="+",type=int,default=[337]);ap.add_argument("--width",type=int,default=32);ap.add_argument("--modes",nargs="+",default=["normal"]);a=ap.parse_args()
    for seed in a.seeds:
        for kind in a.kinds:
            for mode in a.modes:run(a.role,a.task,ck_name(a.family,kind,seed,a.width),seed,mode)

