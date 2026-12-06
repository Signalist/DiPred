"""An explicitly target-informed directional diagnostic, outside the deployed models."""
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from stage_data import HERE,VALID,device
from stage_addition import overlay
from stage_model import batch
from support_span import span_projection

NAMES=("base","energy","orthogonal_energy","oracle_gain","best_alignment")


def patches(a,local):
    n,t,c,h,w=a.shape
    if not local:
        return a.reshape(n,1,t*c*h*w)
    return a.reshape(n,t,c,h//4,4,w//4,4).permute(0,1,3,5,2,4,6).reshape(n,t*(h//4)*(w//4),c*16)


def values(target,controls,model,local):
    p=lambda x:patches(x,local).double()
    e=p(target)
    common=torch.stack([p(a) for a in controls],-1)
    raw=torch.stack([p(a) for a in model],-1)
    remaining=span_projection(common,raw)
    gram=remaining.transpose(-1,-2)@remaining
    align=remaining.transpose(-1,-2)@e[...,None]
    inv=torch.linalg.pinv(gram,hermitian=True,rcond=1e-6)
    best=inv@align
    gain=(best*align).sum((-1,-2))
    assert torch.isfinite(gain).all() and gain.min()>-1e-9
    assert (gain-e.square().sum(-1)).max()<1e-6
    return torch.stack((e.square().mean((1,2)),raw.square().mean((1,2,3)),
                        remaining.square().mean((1,2,3)),gain.mean(1)/e.shape[-1],
                        align.abs().mean((1,2,3))/e.shape[-1]),1).cpu().numpy()


@torch.inference_mode()
def run():
    device()
    records=[]
    for role in VALID:
        raw,view=overlay(role)
        data={**raw,**view}
        for i in range(0,len(view["meta"]),8):
            ix=slice(i,i+8)
            (_,_,q,h,scale,stage),y=batch(data,ix,"stage")
            target=((y-h)/scale).transpose(1,2)
            n,t,_,w,l=target.shape
            low=F.avg_pool2d(target.flatten(0,1),2).reshape(n,t,2,w//2,l//2)
            point=F.avg_pool2d(q.flatten(0,1).sinh(),2).reshape(n,t,-1,w//2,l//2)
            b,v,c,dc=point[:,:,28:30],point[:,:,8:10],point[:,:,32:34],point[:,:,34:36]
            base=[b-c,v-c,b-v,dc]
            live=stage.sinh()
            projection=[live[:,:,j,k:k+2] for j in (0,1) for k in (0,2)]
            moved=[a.roll((4,8),dims=(-2,-1)) for a in projection]
            for comparison,fields in (("original",projection),("displaced",moved)):
                for label,local in (("single_window",False),("block_lead",True)):
                    v=values(low,base,fields,local)
                    for row,nums in zip(view["meta"][ix],v):
                        records.append(dict(row,role=role,mode=comparison,scope=label,
                                            **dict(zip(NAMES,nums))))
        print(role,len(view["meta"]),flush=True)
    data=pd.DataFrame(records)
    data.to_csv(HERE/"span_windows.csv.gz",index=False)
    keys=["role","domain","rate","mode","scope"]
    f=data.groupby(keys+["file"])[list(NAMES)].mean().groupby(level=keys).mean()
    f["oracle_pct"]=100*f.oracle_gain/f.base
    f["remaining_energy_percent"]=100*f.orthogonal_energy/f.energy
    f.to_csv(HERE/"span_domains.csv")

if __name__=="__main__":
    run()
