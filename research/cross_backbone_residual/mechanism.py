"""Descriptive physical statistics, never used to construct a forecast."""
import sys
import h5py
import numpy as np
import pandas as pd
import torch
from .data import ARMS,CACHE,OUT,RAW,configure,field,layout,rows,tape_file

def corr(x,y):
    x=x-x.mean((-2,-1),keepdim=True);y=y-y.mean((-2,-1),keepdim=True)
    return (x*y).mean((-2,-1))/(x.square().mean((-2,-1))*y.square().mean((-2,-1))).sqrt().clamp_min(1e-20)

def describe(r):
    # [issue, channel, physical lead, y, x]. All output rows retain the lead.
    n,c,t,h,w=r.shape
    avg=lambda x:x.mean((0,-2,-1)).expand(c,t)
    power=r.square()
    em=r.mean(2,keepdim=True)
    freq=torch.fft.rfft2(r,dim=(-2,-1),norm="forward").abs().square()
    fx=torch.fft.rfftfreq(w,device=r.device);fy=torch.fft.fftfreq(h,device=r.device)
    radial=(fx[None]**2+fy[:,None]**2).sqrt();weights=torch.full_like(fx,2.);weights[0]=weights[-1]=1.
    high=(freq*(radial>=.25)*weights).sum((-1,-2)).mean(0)
    halves=(r[:n//2].mean(0)*r[n//2:].mean(0)).mean((-1,-2))
    stats=dict(power=avg(power),mean_power=avg(em.square()),dynamic=avg((r-em).square()),
               spatial_high=high,spatial_low=avg(power)-high,half_file_bias_product=halves,
               mean_field_power=r.mean(0).square().mean((-1,-2)),
               neighbor_x=corr(r[...,:,1:],r[...,:,:-1]).mean(0),
               neighbor_y=corr(r[...,1:,:],r[...,:-1,:]).mean(0))
    for lag in (1,2,4,8):
        stats[f"same_lead_lag{lag}"]=corr(r[lag:],r[:-lag]).mean(0) if n>lag else torch.full_like(high,float("nan"))
    stats["within_lead_corr"]=torch.cat([torch.full_like(high[:,:1],float("nan")),corr(r[:,:,1:],r[:,:,:-1]).mean(0)],1)
    stats["reset20to1"]=corr(r[1:,:,:1],r[:-1,:,-1:]).mean(0).expand(c,t)
    stats["reset_power_ratio"]=(r[1:,:,:1].square().mean((0,-1,-2))/r[:-1,:,-1:].square().mean((0,-1,-2))).expand(c,t)
    df=pd.DataFrame({k:v.contiguous().cpu().numpy().reshape(-1) for k,v in stats.items()})
    df["lead"]=np.tile(np.arange(1,21),2);df["channel"]=np.repeat(["u","v"],20)
    return df

def main(role):
    rec=[]
    for row in rows(role):
        f=row["file"];start,n=layout(role,row)
        if role in ("fit","val"):
            z=torch.load(tape_file(role,f));y=z["w"][1:].cuda()
        else:
            with h5py.File(RAW/f) as src:
                y=torch.stack([field(src,start+20*(j+1)) for j in range(n)]).cuda()
        for back in ARMS:
            if role in ("fit","val"):b=z["b"][back].cuda()
            else:
                a=np.load(CACHE/"issued"/role/back/(f+".npy"),mmap_mode="r")
                b=torch.from_numpy(a[:,0].copy()).cuda()
            rec.append(describe((y-b).double()).assign(file=f,re=row["re"],back=back,role=role))
    pd.concat(rec).to_csv(OUT/f"structure-{role}.csv.gz",index=False)
if __name__=="__main__":
    configure()
    for role in sys.argv[1:]:main(role)
