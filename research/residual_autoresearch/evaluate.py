"""Read-only weights; old CL physical scorer. Free episodes defer every target read."""
import argparse
import time
import numpy as np
import torch
from research.temporal_residual.data import panel
from research.temporal_residual.evaluation import origins,load_block,fingerprint
from research.observable_dynamics.score import FRAMES,WINDOWS,measures
from .deploy import Predictor
from .record import OUT,MODELS,experiment,sha,read


@torch.inference_mode()
def run(role,task,kind,seed,steps):
    if role in ("test","cylinder"):
        from .lock import verify
        locked=verify()
        if f"{kind}-{seed}-{steps}" not in locked["allowed"][task]: raise ValueError((task,kind,seed))
    elif role not in ("validation","calibration"):raise ValueError(role)
    path=OUT/"legal"/f"{role}_{task}_{kind}_{seed}_{steps}.npz"
    if path.exists():return
    tag=f"{kind}-{seed}-{steps}"
    ck=MODELS/f"{tag}.pt"
    with experiment(f"E-{role}-{task}-{tag}",tag,"Frozen physical protocol",dict(seed=seed,task=task,role=role,start_weights=sha(ck))) as cost:
        net=Predictor(kind,seed,steps,task)
        if task=="short":h,b,y,meta=panel(role)
        else:meta=origins(role)
        secs=0.;fs=[];ws=[];receipts=[]
        for i in range(0,len(meta),8):
            ids=meta[i:i+8];initial=h[i:i+8] if task=="short" else load_block(ids,0)
            net.reset(initial);frames=[];windows=[];released=[]
            for j in range(1 if task=="short" else 9):
                hin=fingerprint(net.h)
                torch.cuda.synchronize();tic=time.perf_counter()
                p=net.issue(b[i:i+8] if task=="short" else None)
                torch.cuda.synchronize();secs+=time.perf_counter()-tic
                receipts.append((i,j,hin,fingerprint(p)))
                if task=="unobserved":released.append(p);continue
                if task=="lttta":f,w=net.score_and_reveal(load_block(ids,j+1))
                else:f,w=measures(p,y[i:i+8])
                frames.append(f);windows.append(w)
            for j,p in enumerate(released):
                f,w=measures(p,load_block(ids,j+1));frames.append(f);windows.append(w)
            fs.append(np.stack(frames,1));ws.append(np.stack(windows,1))
        np.savez_compressed(path,frame=np.concatenate(fs),window=np.concatenate(ws),frame_keys=FRAMES,window_keys=WINDOWS,
             files=[r["file"] for r in meta],starts=[r["start"] for r in meta],receipts=receipts,seconds=secs,calls=net.native.calls,
             weight_sha=sha(ck),sources=sha(OUT/"sources.json"),params=sum(p.numel() for p in net.head.parameters()))
        cost.update(result=str(path.relative_to(OUT)),calls=net.native.calls)
        print(role,task,tag,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("role");ap.add_argument("--tasks",nargs="+",required=True);ap.add_argument("--kinds",nargs="+",required=True);ap.add_argument("--seeds",nargs="+",type=int,default=[271]);ap.add_argument("--steps",type=int,required=True);a=ap.parse_args()
    for task in a.tasks:
        for kind in a.kinds:
            for seed in a.seeds:run(a.role,task,kind,seed,a.steps)
