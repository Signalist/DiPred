"""Offline positive control for residual information at the current frozen anchor."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_anchor import contexts_source, contexts_deploy, packet
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save
from issue_anchor import data
from kinematics_data import digest
from score_blend import KEYS, METRICS, file_view
from split_state_data import FROZEN, PRIOR, frozen_fields

HERE=Path(__file__).resolve().parent
OUT=HERE/"visible_residual"
SIGNALS=("first_visible","previous_visible","four_previous_visible")


def conditional(residual):
    full=residual.shape
    warm1=torch.zeros_like(residual[:,:,:1])
    warm4=torch.zeros_like(residual[:,:,:4])
    return {
        "first_visible":torch.cat((warm1,residual[:,:,:1].expand(-1,-1,full[2]-1,-1,-1)),dim=2),
        "previous_visible":torch.cat((warm1,residual[:,:,:-1]),dim=2),
        "four_previous_visible":torch.cat((warm4,residual[:,:,:-4]),dim=2),
    }


def calibrate(rows,residual,idx):
    r=rows.iloc[idx]
    e=residual[idx]
    counts=r.groupby(["domain","file"]).file.transform("size").to_numpy()
    domains=r.groupby("domain").file.transform("nunique").to_numpy()
    risks=r.assign(risk=e.square().mean((1,2,3,4)).cpu().numpy()).groupby(["domain","file"]).risk.mean().groupby(level=0).mean()
    w=e.new_tensor(1/(counts*domains*r.domain.map(risks).to_numpy())).reshape(-1,1)
    coefficients={}
    for label,feature in conditional(e).items():
        a=(e*feature).mean((1,3,4))
        b=feature.square().mean((1,3,4))
        coefficients[label]=(w*a).sum(0)/(w*b).sum(0).clamp_min(1e-20)
    return coefficients


def anchor(raw,book,ids,tag):
    p=packet(raw,book)
    return frozen_fields(p,PRIOR/str(FROZEN)/str(tag),ids)


@torch.inference_mode()
def collect():
    rows,raw,stamp=data("source")
    outputs={}
    chosen={}
    for tag in (*range(4),"deployment"):
        book,parents,views=(contexts_deploy(rows,raw,stamp) if tag=="deployment" else contexts_source(rows,raw,stamp,tag))
        train=np.arange(len(rows)) if tag=="deployment" else np.flatnonzero(rows.fold.ne(tag))
        c=anchor(raw,book,np.arange(len(rows)),tag)
        fit=calibrate(rows,raw["y"].cuda()-c,train)
        chosen[str(tag)]={"source":parents,"train_windows":len(train),"coefficient":{n:v.cpu().tolist() for n,v in fit.items()}}
        for scope,r,features,issued,ids,_ in views:
            point=c[ids] if scope=="source_balanced" else anchor(features,issued,ids,tag)
            y=features["y"][ids].cuda()
            raw_cases=[]
            e=y-point
            output_rows(raw_cases,r.iloc[ids],"frozen_split",480,FROZEN,point.cpu(),y.cpu(),point.cpu())
            for name, observed in conditional(e).items():
                a=fit[name].view(1,1,20,1,1)
                y_=point+a*observed
                output_rows(raw_cases,r.iloc[ids],name,480,FROZEN,y_.cpu(),y.cpu(),point.cpu())
            outputs.setdefault(scope,[]).append(pd.DataFrame(raw_cases))
        print(tag,"offline visibility assessed",flush=True)
    return outputs,chosen,stamp


def main():
    from audit_coverage import write

    outputs,chosen,signature=collect()
    OUT.mkdir(exist_ok=True)
    write(OUT/"calibration.json",chosen)
    for scope,parts in outputs.items():
        folder=OUT/scope
        folder.mkdir(exist_ok=True)
        table=pd.concat(parts,ignore_index=True)
        table.to_csv(folder/"physical_leads.csv.gz",index=False,compression=GZIP)
        byfile=file_view(table)
        byfile.to_csv(folder/"files.csv.gz",index=False,compression=GZIP)
        ave=byfile.groupby([*KEYS[:5],"seed"])[METRICS].mean().reset_index()
        ave.to_csv(folder/"absolute.csv",index=False)
        save(folder,scope=scope,future_truth_used_offline=True,never_a_deployment_arm=True,
             new_native_denoises=0,new_confirmation_opened=0)
        p=ave.query('rate=="pooled"').pivot(index=["domain","panel"],columns="arm",values="mse")
        print(scope,(100*(1-p.div(p.frozen_split,axis=0))).round(3).to_string(),flush=True)
    save(OUT,code=digest(Path(__file__)),source=signature,offline_only=True,
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    setup()
    main()
