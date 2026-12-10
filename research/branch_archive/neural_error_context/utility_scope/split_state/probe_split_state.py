"""Compare frozen spatial state with equally wide causal prefix readouts."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save, trusted
from fit_split_state import HERE, OUT as FIT, prepare
from issue_anchor import data
from kinematics_data import digest
from score_blend import KEYS, METRICS, file_view
from split_field_net import StateCorrector, pool, size
from split_state_data import FROZEN, assemble

OUT=HERE/"representation_probe"
GROUPS=("current_only","state_only","current_prefix","current_state")


def columns(v):
    return v.permute(0,2,3,4,1).reshape(-1,v.shape[1])


@torch.inference_mode()
def embeddings(net,p,idx):
    f=net.encoder(p.native[idx])
    g=net.summary(f)
    init=net.observed(p.initial[idx])
    z=net.dynamics(f,g,init,"four","natural")
    N,_,T,H,W=f.shape
    lead=torch.linspace(1/20,1,20,device=f.device).view(1,1,T,1,1).expand(N,1,T,H,W)
    scale=p.scale[idx]
    norm=(size(p.direction[idx])/scale).log1p().expand(N,1,T,H,W)
    groups=(f,z,torch.cat((f,g),dim=1),torch.cat((f,z),dim=1))
    return {k:columns(torch.cat((a,lead,norm),dim=1)) for k,a in zip(GROUPS,groups)}


def fit(net,p,y,w,meta,chosen):
    count=meta.groupby(["domain","file"]).file.transform("size").to_numpy()
    n=meta.groupby("domain").file.transform("nunique").to_numpy()
    scale=p.scale.flatten()[chosen].cpu().numpy()
    weight=torch.from_numpy((scale**2/(count*n*w[chosen].cpu().numpy())).astype(np.float64)).cuda()
    banks={}
    for j in np.array_split(np.arange(len(chosen)),max(1,(len(chosen)+23)//24)):
        idx=chosen[j]
        e=columns(pool(y[idx]-p.centre[idx])/p.scale[idx]).double()
        weights=weight[j,None].expand(-1,20*8*16).reshape(-1,1)
        for k,x_ in embeddings(net,p,idx).items():
            x=torch.cat((torch.ones_like(x_[:,:1]),x_),dim=1).double()
            a,b=(x.T@(weights*x),x.T@(weights*e))
            if k in banks:
                banks[k][0]+=a
                banks[k][1]+=b
            else:
                banks[k]=[a,b]
    coeff={}
    for k,(a,b) in banks.items():
        diag=a.diag().clone()
        diag[0]=0
        coeff[k]=torch.linalg.solve(a+torch.diag(.01*diag+a[0,0]*1e-9),b).float()
    return coeff


@torch.inference_mode()
def main():
    rows,raw,stamp=data("source")
    boards={}
    roots={}
    for fold in range(4):
        p,y,w,_,allowed,views,links=prepare(rows,raw,stamp,fold)
        path=FIT/str(FROZEN)/str(fold)/"four_native"
        trusted(path,"step480.pt")
        model=StateCorrector().cuda().eval()
        model.load_state_dict(torch.load(path/"step480.pt",map_location="cpu",weights_only=True))
        fit_=fit(model,p,y,w,rows.iloc[allowed],allowed)
        roots[str(fold)]=dict(checkpoint=digest(path/"step480.pt"),fit_views=links)
        for scope,r,x,field,idx,_ in views:
            actual,_=assemble(r,x,field,idx,stamp,fold,scope)
            centre=pool(actual.centre)
            coarse=pool(x["y"][idx].cuda())
            predicts={k:[] for k in GROUPS}
            for j in np.array_split(np.arange(len(idx)),max(1,(len(idx)+15)//16)):
                for k,v in embeddings(model,actual,j).items():
                    a=torch.cat((torch.ones_like(v[:,:1]),v),dim=1)
                    field_=(a@fit_[k]).reshape(len(j),20,8,16,2).permute(0,4,1,2,3)*actual.scale[j]
                    predicts[k].append(field_)
            records=[]
            output_rows(records,r.iloc[idx],"coarse_frozen_split",480,FROZEN,centre.cpu(),coarse.cpu(),centre.cpu())
            for k,arr in predicts.items():
                z=(centre+torch.cat(arr)).cpu()
                output_rows(records,r.iloc[idx],k,480,FROZEN,z,coarse.cpu(),centre.cpu())
            boards.setdefault(scope,[]).append(pd.DataFrame(records))
        print(fold,"held representation evaluated",flush=True)
    OUT.mkdir(exist_ok=True)
    for scope,items in boards.items():
        path=OUT/scope
        path.mkdir(exist_ok=True)
        raw_=pd.concat(items,ignore_index=True)
        raw_.to_csv(path/"coarse_leads.csv.gz",index=False,compression=GZIP)
        f=file_view(raw_)
        f.to_csv(path/"files.csv.gz",index=False,compression=GZIP)
        a=f.groupby(KEYS[:5])[METRICS].mean().reset_index()
        a.to_csv(path/"absolute.csv",index=False)
        save(path,scope=scope,grid=[8,16],code=digest(Path(__file__)),frozen_encoders=roots,
             new_native_denoises=0,new_confirmation_opened=0)
        m=a.query('rate=="pooled"').pivot(index=["domain","panel"],columns="arm",values="mse")
        print(scope,(100*(1-m.div(m.coarse_frozen_split,axis=0))).round(4).to_string(),flush=True)


if __name__=="__main__":
    setup()
    main()
