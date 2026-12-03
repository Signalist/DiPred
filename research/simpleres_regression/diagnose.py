"""Diagnostics on frozen direct predictions. Group membership never changes a forecast used for scoring."""
import json
import numpy as np
import pandas as pd
import torch
from research.diffusion_ts.data import load_simple
from research.structured_residual.core import Native
from .data import OUT, CFG, base_data, confirm
from .evaluate import load_fit
from .model import delta


@torch.no_grad()
def main():
    lock=json.loads((OUT/"lock.json").read_text())
    ext=json.loads((OUT/"extended-lock.json").read_text())["design"]
    Native()
    rows=[]
    regions=[]
    for role in ("fit","selection","confirmation"):
        h,b,y,meta=confirm() if role=="confirmation" else base_data(role)
        frame=pd.DataFrame(meta)
        order=np.arange(len(h))
        perm={"aligned":order}
        for tag,keys in [("other_start",["file"]),("other_angle",["group","start"])]:
            idx=order.copy()
            for _,group in frame.groupby(keys[0] if len(keys)==1 else keys):
                ids=group.sort_values(["file","start"]).index.to_numpy()
                assert len(ids)>1
                idx[ids]=np.roll(ids,1)
            perm[tag]=idx
        for seed in CFG["seeds"]:
            m,mean,sd,_=load_simple(seed,"cuda")
            for name,(model,kind,mu,scale) in [("C0",(m,"flat",mean,sd)),
                                     ("selected",load_fit(OUT/f"{lock['winner']}-{seed}.pt")),
                                     ("extended",load_fit(OUT/f"extended-{ext}-{seed}.pt"))]:
                for edit,idx in perm.items():
                    d=torch.cat([delta(model,kind,x,p,mu,scale) for x,p in zip(h[idx].split(12),b.split(12))])
                    r=y-b
                    if edit=="aligned":
                        for start in (0,10):
                            z,t=d[:,:,start:start+10],r[:,:,start:start+10]
                            for ky,ys in enumerate((slice(0,16),slice(16,32))):
                                for kx,xs in enumerate((slice(0,32),slice(32,64))):
                                    zc,tc=z[...,ys,xs],t[...,ys,xs]
                                    values=torch.stack([tc.square(),zc.square(),2*tc*zc],-1).mean((1,2,3,4)).cpu().tolist()
                                    for row,(energy,q,a) in zip(meta,values):
                                        regions.append(dict(role=role,method=name,seed=seed,file=row["file"],start=row["start"],
                                            lead_from=start+1,y_half=ky,x_half=kx,native=energy,Q=q,A=a))
                    for component in ("common","within"):
                        dr=[z.mean(2,keepdim=True) if component=="common" else z-z.mean(2,keepdim=True)
                            for z in (d,r)]
                        dc,rc=dr
                        q=dc.square().mean((1,2,3,4))
                        a=(2*dc*rc).mean((1,2,3,4))
                        ref=rc.square().mean((1,2,3,4))
                        for row,v in zip(meta,torch.stack([q,a,ref],1).cpu().tolist()):
                            rows.append(dict(role=role,method=name,seed=seed,intervention=edit,component=component,
                                file=row["file"],group=row["group"],aoa=row["aoa"],start=row["start"],
                                Q=v[0],A=v[1],native=v[2]))
    pd.DataFrame(regions).to_csv(OUT/"spatial-regions.csv.gz",index=False)
    pd.DataFrame(rows).to_csv(OUT/"direction-intervention.csv.gz",index=False)


if __name__=="__main__":
    main()
