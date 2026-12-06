"""Bound directional opportunity at matched local energy using existing true targets."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from kinematics_data import digest
from material import ANCHOR
from physical_metrics import rows

from extract import HERE, MODELS
from features import CHUNKS
from screen import read

OUT=HERE/"direction_limit"
HISTORY="strong_state_history"


def pack(a,size):
    n,c,t,h,w=a.shape
    shape=(n,h//size[0],w//size[1])
    v=a.reshape(n,c,t,h//size[0],size[0],w//size[1],size[1])
    return v.permute(0,3,5,1,2,4,6).reshape(*shape,-1)


def unpack(v,t,size):
    n,h,w,_=v.shape
    return v.reshape(n,h,w,2,t,*size).permute(0,3,4,1,5,2,6).reshape(n,2,t,h*size[0],w*size[1])


def normalize(v):
    n=torch.linalg.vector_norm(v,dim=-1,keepdim=True)
    valid=n.gt(1e-12)
    return (v/n.clamp_min(1e-12))*valid


def span(a,b,e,radius):
    u=normalize(a)
    rest=b-(b*u).sum(-1,keepdim=True)*u
    v=normalize(rest)
    projected=(e*u).sum(-1,keepdim=True)*u+(e*v).sum(-1,keepdim=True)*v
    length=projected.norm(dim=-1,keepdim=True)
    # The fixed ball is shared across native and history candidates.
    safe=(radius/length.clamp_min(1e-14)).clamp(max=1)
    return projected*safe


def action(a,b,c,e,r,kind):
    if kind=="native_span":
        return span(a,b,e,r)
    if kind=="history_span":
        return span(a,c,e,r)
    score=(b*e).sum(dim=-1,keepdim=True)/b.square().sum(dim=-1,keepdim=True).clamp_min(1e-16)
    return score.clamp(min=0 if kind=="positive" else -1,max=1)*b


def investigate(item,label):
    fields=item["fields"]
    view=[fields[k].double().cuda() for k in (ANCHOR,"y",*MODELS,HISTORY)]
    s,y,h,m,q=view
    collect=[]
    theory=[]
    for label_size,size in (("full_field",(32,64)),("local_tiles",(8,16))):
        for kind in ("positive","signed","native_span","history_span"):
            assembled=[]
            verdicts=[]
            for dl in zip(*(v.split(CHUNKS,dim=2) for v in (h-s,m-s,q-s,y-s))):
                dh,dn,ref,e=[pack(d,size) for d in dl]
                bound=dn.norm(dim=-1,keepdim=True)
                update=action(dh,dn,ref,e,bound,kind)
                assert ((update.norm(dim=-1,keepdim=True)-bound)<2e-8).all()
                value=unpack(update,dl[-1].shape[2],size)
                assembled.append(value)
                if kind in ("positive","signed"):
                    valid=bound[...,0].gt(1e-10)
                    reversed_=(dn*e).sum(-1)<0
                    verdicts.append((valid&reversed_).sum(dim=(1,2)).double()/valid.sum(dim=(1,2)).clamp_min(1))
            corrected=s+torch.cat(assembled,dim=2)
            points=rows(item["meta"],kind,corrected,y,s)
            collect.append(pd.DataFrame(points).assign(cohort=label,allocation=label_size))
            if verdicts and kind=="positive":
                for i,z in enumerate(torch.stack(verdicts,dim=1).tolist()):
                    theory.append(dict(item["meta"][i],cohort=label,allocation=label_size,
                                       negative_dot_fraction=float(np.mean(z))))
        collect.append(pd.DataFrame(rows(item["meta"],"simple_refit",s,y,s)).assign(cohort=label,allocation=label_size))
    return pd.concat(collect),pd.DataFrame(theory)


def main():
    OUT.mkdir(exist_ok=True)
    a,b,info=read()
    pairs=[investigate(v,n) for v,n in ((a,"development"),(b,"existing_extension"))]
    raw=pd.concat([p[0] for p in pairs],ignore_index=True)
    verdict=pd.concat([p[1] for p in pairs],ignore_index=True)
    assert len(raw)==450*20*2*5
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False)
    verdict.to_csv(OUT/"negative_direction.csv",index=False)
    k=["cohort","panel","domain","stratum","allocation","role","rate","file","arm"]
    values=["mse","dynamic","mean_field","lag1","lag4","energy","dot"]
    f=raw.groupby(k)[values].mean().reset_index()
    rows_=[]
    for dims,g in f.groupby(k[:5]):
        for arm,ref in (("positive","simple_refit"),("signed","positive"),
                        ("native_span","simple_refit"),("history_span","simple_refit"),
                        ("native_span","history_span")):
            for metric in ("mse","dynamic","lag1"):
                score=paired(g[g.arm.isin((arm,ref))],metric,"arm",arm,ref)
                if score:
                    rows_.append(dict(zip(k[:5],dims),arm=arm,reference=ref,metric=metric,**score))
    pd.DataFrame(rows_).to_csv(OUT/"paired.csv",index=False)
    f.to_csv(OUT/"files.csv",index=False)
    receipt=dict(code=digest(Path(__file__)),extraction=digest(HERE/"extract.json"),physical_leads=len(raw),
                 target_visible_diagnostic=True,rank_native=2,rank_history=2,identical_energy_bound=True,
                 extension_data_used_for_fitting=False,confirmation_files_opened=0,new_native_calls=0)
    (OUT/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("Verified matched-energy geometric upper bounds on",len(raw),"physical lead records.")


if __name__=="__main__":
    main()
