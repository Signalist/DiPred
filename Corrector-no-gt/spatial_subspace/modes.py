"""Separate individual mode tracking from subspace tracking, with an overlapping-patch check."""
import torch
import torch.nn.functional as F
import pandas as pd
from flow import Native,fields
from .common import OUT,Background,batches,issue
from .patches import spectral,diagnostics,K


def run():
    native,bg=Native(),Background()
    out=[]
    for rows,x in batches('development',[400,40],400):
        mu=bg.memory(x)
        path=list(issue(native,bg,x,mu,400,lambda i,h,b,t,m,c:c))
        y=fields(rows,20,400)
        for t,h,b,c,_ in path:
            if t not in [0,20,80,180,380]:continue
            r=y[:,:,t:t+20]-b-c
            for size,stride in [(4,4),(4,2),(3,1)]:
                frames=r.transpose(1,2).reshape(-1,2,32,64)
                m=F.unfold(frames,size,stride=stride).reshape(len(x),20,2*size**2,-1)
                vals,v=spectral(m)
                q=v[...,-K:].flip(-1)
                align=(q[:,:-1].transpose(-1,-2)@q[:,1:]).square()
                other=(q[:,:10].transpose(-1,-2)@q[:,10:]).square()
                gaps=(vals[...,1:]-vals[...,:-1])/vals[...,-1:].clamp_min(1e-24)
                z=dict(top_mode_cos2=align[:,:,0,0].mean(1),ordered_modes_cos2=align.diagonal(dim1=-1,dim2=-2).mean((1,2)),
                       subspace=align.sum((-1,-2)).mean(1)/K,lag10=other.sum((-1,-2)).mean(1)/K,
                       capt=(vals[...,-K:].sum(-1)/vals.sum(-1)).mean(1),gap_k=gaps[...,-K].mean(1),
                       min_inner_gap=gaps[...,-K+1:].amin(-1).mean(1))
                mat=torch.stack(list(z.values()),1).cpu().numpy()
                for j,row in enumerate(rows):
                    out.append(dict(file=row['file'],start=row['start'],first=t+1,patch=size,stride=stride,
                                    **dict(zip(z,mat[j]))))
    pd.DataFrame(out).to_csv(OUT/'individual_modes.csv',index=False)


if __name__=='__main__':
    with torch.no_grad():run()
