"""Offline response of the existing Native head to matched query mixing."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from conditional_head import ConditionalHead
from fit_additive_history_query import measured
from fit_conditional_writes import OUT as ORIGINAL
from fit_dynamic import setup
from fit_mixed_piv import subset
from fit_phase import GZIP,save,trusted
from fit_query_gate import HERE
from fit_split_state import prepare
from issue_anchor import data
from kinematics_data import digest
from piv_bridge import CACHE,OUT as BRIDGE,SPLITS,loaded_bridge
from query_gate import candidates,requery
from score_blend import read
from split_state_data import assemble

OUT=HERE/"frozen_query_response"
VALUES=(0.,.25,.5,.75,.9,.95,1.)


@torch.inference_mode()
def project(p,y,meta,fold,scope):
    source=ORIGINAL/"42"/str(fold)
    checkpoint=source/"local_additive"/"step1440.pt"
    trusted(checkpoint.parent,checkpoint.name)
    net=ConditionalHead().cuda().eval()
    net.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
    j=torch.arange(len(y),device=p.native.device)
    y=y.to(j.device)
    result=[]
    for i in j.split(16):
        s=subset(p,i)
        k=torch.arange(len(i),device=i.device)
        nf,_,n,h=candidates(s,k)
        rows=meta.iloc[i.cpu().numpy()][["domain","panel","file","origin","rate","input_sha256"]]
        errors=[]
        for value in VALUES:
            gate=n.new_full(n[:,:1].shape,value)
            features=requery(nf,n,h,gate)
            point=net(replace(s,native=features),k,"local_additive")[0]
            errors.append((point-y[i]).square().mean((1,2,3,4)))
        current=torch.stack(errors,1)
        assert torch.isfinite(current).all()
        v,idx=current.min(1)
        grid=n.new_tensor(VALUES)
        block=rows.assign(scope=scope,oracle_mse=v.cpu().numpy(),oracle_native_weight=grid[idx].cpu().numpy())
        for index,value in enumerate(VALUES):
            block[f"weight_{value:.2f}"]=current[:,index].cpu().numpy()
        result.append(block)
    file=pd.concat(result,ignore_index=True)
    true=read(source/scope,"physical_leads.csv.gz").query('checkpoint==1440 and arm=="local_additive"')
    exact=true.groupby("input_sha256").mse.mean()
    got=file.set_index("input_sha256")["weight_1.00"]
    assert set(exact.index)==set(got.index)
    np.testing.assert_allclose(got.loc[exact.index],exact,atol=3e-9,rtol=7e-6)
    return file,digest(checkpoint)


def run():
    setup()
    r,raw,stem=data("source")
    note=trusted(BRIDGE,"roster.csv.gz")
    p=CACHE/note["cache"]
    assert digest(p)==note["cache_sha256"]
    archive=torch.load(p,map_location="cpu",weights_only=True)
    values,weights=[],{}
    for fold in range(4):
        _,_,_,_,_,views,_=prepare(r,raw,stem,fold)
        for scope,meta,x,anchor,ids,_ in views:
            if scope=="source_released":
                q,_=assemble(meta,x,anchor,ids,stem,fold,scope)
                view,ip=project(q,x["y"][ids],meta.iloc[ids],fold,scope)
                values.append(view)
                weights[str(fold)]=ip
        m,q,y,_,_=loaded_bridge(fold)
        q,_=measured(q,archive,fold,r)
        scope="measured_expanded" if fold==3 else "measured_original"
        ids=np.flatnonzero(m.panel.eq(scope)&m.group.isin(SPLITS[fold]))
        view,_=project(subset(q,ids),y[ids],m.iloc[ids],fold,scope)
        values.append(view)
    raw=pd.concat(values,ignore_index=True)
    assert raw.input_sha256.is_unique
    fields=[f"weight_{k:.2f}" for k in VALUES]
    cols=["scope","domain","panel","file"]
    primary=raw.groupby(cols)[[*fields,"oracle_mse"]].mean().groupby(level=[0,1,2]).mean().reset_index()
    for k in ("oracle_mse",*fields):
        primary[k+"_vs_native_pct"]=100*(1-primary[k]/primary["weight_1.00"])
    OUT.mkdir(exist_ok=True)
    raw.to_csv(OUT/"windows.csv.gz",index=False,compression=GZIP)
    primary.to_csv(OUT/"physical_risk.csv",index=False)
    save(OUT,code=digest(Path(__file__)),source=stem,locked_weights=weights,seed=42,values=list(VALUES),
         offline_hindsight=True,no_fitting=True,new_native_denoises=0,new_confirmation_opened=0)
    print(primary[["scope","domain","oracle_mse_vs_native_pct","weight_0.90_vs_native_pct",
                   "weight_0.95_vs_native_pct"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
