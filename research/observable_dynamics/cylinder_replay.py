"""Score the diffusion tape with the singleton batch used to build the historical cylinder cache."""
import time
import numpy as np
import torch
from .common import OUT,panel
from .score import measures,net_for,FRAMES,WINDOWS
from .freeze import verify
from research.temporal_residual.evaluation import fingerprint


@torch.inference_mode()
def run(name,seed,native):
    verify()
    path=OUT/f"score_cylinder_short_{name}_{seed}.npz"
    if path.exists(): return
    h,b,y,meta=panel("cylinder")
    net=net_for(name,"short",seed,native)
    frame=[];win=[];receipts=[];seconds=0.;before=native.calls
    for i in range(len(h)):
        x=h[i:i+1].contiguous()
        torch.cuda.synchronize();tic=time.perf_counter()
        p,_=net.issue(x,b[i:i+1])
        torch.cuda.synchronize();seconds+=time.perf_counter()-tic
        receipts.append((i,0,fingerprint(x),fingerprint(p)))
        f,w=measures(p,y[i:i+1])
        frame.append(f);win.append(w)
    np.savez_compressed(path,frame=np.concatenate(frame)[:,None],window=np.concatenate(win)[:,None],
        frame_keys=FRAMES,window_keys=WINDOWS,files=[r["file"] for r in meta],starts=[r["start"] for r in meta],
        seconds=seconds,calls=native.calls-before,cached_native=True,receipts=np.array(receipts))
    print("cylinder","short",name,seed,"singleton",flush=True)
