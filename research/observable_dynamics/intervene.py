"""Offline one-time state replacements after issuing block four. Calibration only."""
import numpy as np
import pandas as pd
import torch
from research.temporal_residual.evaluation import origins,load_block
from .common import OUT,Native
from .score import net_for,issue,measures


def replacement(kind,p,y):
    pm,ym=p.mean(2,keepdim=True),y.mean(2,keepdim=True)
    pc,yc=p-pm,y-ym
    if kind=="issued": return p
    if kind=="truth": return y
    if kind=="mean": return ym+pc
    if kind=="dynamics": return pm+yc
    if kind=="reversed": return pm+yc.flip(2)
    a,t=[torch.fft.rfft(v,dim=2) for v in (pc,yc)]
    phase,amplitude=(t,a) if kind=="phase" else (a,t)
    return pm+torch.fft.irfft(phase/phase.abs().clamp_min(1e-15)*amplitude.abs(),n=20,dim=2)


@torch.inference_mode()
def main():
    meta=origins("calibration")
    rows=[];native=Native()
    for name in ("raw","simple","episode_plain","transport-mixed"):
        for kind in ("issued","truth","mean","dynamics","reversed","phase","amplitude"):
            net=net_for(name,"unobserved",42,native)
            for off in range(0,len(meta),8):
                ids=meta[off:off+8]
                h=load_block(ids,0)
                if hasattr(net,"reset"): net.reset(h)
                for j in range(9):
                    p,_=issue(net,"unobserved",h)
                    h=p
                    if j<3: continue
                    y=load_block(ids,j+1)
                    f,w=measures(p,y)
                    if j==3: h=replacement(kind,p,y)
                    for m,fs,ws in zip(ids,f,w):
                        rows.append([name,kind,m["file"],m["start"],j+1,fs[...,0].mean(),
                            ws[...,0].mean(),fs[...,1].mean(),fs[...,7].mean(),fs[...,8].mean(),
                            fs[...,5].mean(),fs[...,6].mean()])
                    if off==0 and name=="transport-mixed" and kind=="issued" and j in (3,4,8):
                        np.savez_compressed(OUT/f"example-block{j+1}.npz",prediction=p[0].cpu().numpy(),
                          truth=y[0].cpu().numpy(),file_id=ids[0]["file"],start=ids[0]["start"])
    pd.DataFrame(rows,columns="method replacement file start block mse mean dynamic pred_energy truth_energy amplitude phase".split()).to_csv(OUT/"intervention.csv.gz",index=False)


if __name__=="__main__": main()
