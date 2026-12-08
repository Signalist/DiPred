"""Evaluate just the fitted ordered-history oscillator on measured calibration inputs (CPU)."""
import subprocess
import time
import numpy as np
import pandas as pd
import torch
from research.temporal_residual.evaluation import origins,measured
from .memory import Memory,modes
from .record import MODELS,ROOT,OUT,SEEDS,sha,append


@torch.no_grad()
def main():
    tic=time.perf_counter();rows=[]
    ids=origins("calibration")
    for seed in SEEDS:
        ckpt=MODELS/f"M-ANCH-{seed}-850.pt";net=Memory("M-ANCH").eval()
        net.load_state_dict(torch.load(ckpt,map_location="cpu")["model"])
        for i in range(0,len(ids),4):
            batch=ids[i:i+4];h=torch.stack([measured(r["file"],r["start"]) for r in batch]);x=modes(h)
            for j in (0,4,8):
                p=net(x,x,torch.zeros_like(x),torch.full((len(h),),j))
                dynamic=(p-p.mean(2,keepdim=True)).square().mean((1,2,3,4))
                for r,v in zip(batch,dynamic.tolist()):rows.append((seed,r["file"],r["start"],j+1,v))
    pd.DataFrame(rows,columns="seed file start block oscillator_dynamic_power".split()).to_csv(OUT/"memory-power.csv",index=False)
    append(dict(id="M-POWER",event="cpu_analysis",parent="M-ANCH",hypothesis="How much of the trained anchor-only dynamic signal survives to window nine?",
        sha=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),data=sha(OUT/"sources.json"),
        command="python -m research.residual_autoresearch.memory_diagnostic",result="memory-power.csv",
        cpu_wall_seconds=time.perf_counter()-tic,calls=0,seed=list(SEEDS),decision="KEEP_RESEARCH"))


if __name__=="__main__":main()
