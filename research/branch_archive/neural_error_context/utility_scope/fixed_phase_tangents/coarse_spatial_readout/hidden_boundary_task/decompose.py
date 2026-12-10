"""Exact component budgets and same-energy direction ceilings on fixed measured forecasts."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from boundary_data import NEAR, design, load_fold, replay
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from local_corrector import expand, pool
from stage_refinement_fields import filestamp


HERE=Path(__file__).resolve().parent
OUT=HERE/"decomposition"
ARMS=("parallel_raw","parallel_motion","parallel_fresh","recurrent_fresh")


def product(a,b):
    return (a*b).mean((1,3,4))


def risk(e,d):
    al=product(e,d)
    size=product(d,d)
    orig=product(e,e)
    return dict(base=orig,energy=size,alignment=al,utility=2*al-size,after=orig-2*al+size)


def budget_direction(e,d,cap):
    # A true-target matched norm oracle. Report its scale and sign only diagnostically.
    al=product(e,d)
    norm=product(d,d)
    gamma=(al/norm.clamp_min(1e-20)).clamp(-1,1)
    power=al/((product(e,e)*norm).sqrt().clamp_min(1e-20))
    return dict(cosine=power,ray_oracle=2*gamma*al-gamma.square()*norm,
                budget_projection=2*al.abs()*(cap/norm.clamp_min(1e-20)).sqrt()-cap,
                spatial_ceiling=2*(product(e,e)*cap).sqrt()-cap,relative_optimal=gamma)


def decompose(e,d,a,past,native,history):
    def fields(v):
        mean=v.mean((3,4),keepdim=True)
        coarse=expand(pool(v))
        return (mean.expand_as(v),coarse-mean,v-coarse)
    all_r=risk(e,d)
    modes=dict(zip(("dc","coarse_demeaned","within_block"),(risk(a0,b0) for a0,b0 in zip(fields(e),fields(d)))))
    for key,value in all_r.items():
        verify=sum(q[key] for q in modes.values())
        torch.testing.assert_close(value,verify,atol=2e-9,rtol=9e-6)
    mode={"complete":all_r,**modes}
    reference=expand(pool(a-past[:,:,-1:]))
    dot=(d*reference).sum(1,keepdim=True)/reference.square().sum(1,keepdim=True).clamp_min(1e-14)
    d_par=dot*reference
    mode.update(along_anchor_jump=risk(e,d_par),across_anchor_jump=risk(e,d-d_par))
    torch.testing.assert_close(mode["along_anchor_jump"]["utility"]+mode["across_anchor_jump"]["utility"],
                               all_r["utility"],atol=2e-9,rtol=9e-6)
    cap=all_r["energy"]
    probes={
        "issued_correction":d,
        "anchor_to_native":expand(pool(native-a)),
        "anchor_to_history":expand(pool(history-a)),
        "anchor_to_observed_trend":expand(pool(past[:,:,-1:]+(past[:,:,-1:]-past[:,:,-2:-1])-a)),
        "anchor_to_last":-reference,
    }
    return mode,{name:budget_direction(e,v,cap) for name,v in probes.items()}


def table(meta,info,role,j,arm,step,key):
    n=len(meta)
    core=pd.DataFrame(meta).loc[np.repeat(np.arange(n),20),["file","group","boundary","rate","origin"]].reset_index(drop=True)
    return core.assign(lead=np.tile(np.arange(1,21),n),role=role,fold=j,arm=arm,step=step,component=key,
                       **{k:v.cpu().numpy().flatten() for k,v in info.items()})


def run():
    setup()
    torch.set_num_threads(4)
    proof=trusted(NEAR,"physical_leads.csv.gz")
    modal=[];directions=[];balances=[]
    for j in (0,1,2):
        folds,binding=load_fold(j)
        roles0=[]
        for role,record in folds.items():
            f,y,aux=record
            ready=design(record)
            a=f["hidden"]; e=y-a
            frame=f["rows"]
            for arm in ARMS:
                for step in (128,384):
                    # The former stage archives only the 384-step final fitting scores.
                    if role=="fitting" and step==128:
                        continue
                    point=replay(j,arm,step,ready)
                    terms,direction=decompose(e,point-a,a,f["x"],f["b"],f["h"])
                    roles0.append(table(frame,dict(mse=terms["complete"]["after"]),role,j,arm,step,"complete"))
                    modal.extend(table(frame,t,role,j,arm,step,name) for name,t in terms.items())
                    directions.extend(table(frame,t,role,j,arm,step,name) for name,t in direction.items())
        known=pd.read_csv(NEAR/str(j)/"leads.csv.gz",low_memory=False)
        keys=["file","origin","boundary","rate","fold","role","arm","lead"]
        q=pd.concat(roles0,ignore_index=True)
        q=q.merge(known,left_on=[*keys,"step"],right_on=[*keys,"checkpoint"],validate="one_to_one")
        assert len(q)==len(pd.concat(roles0))
        np.testing.assert_allclose(q.mse_x,q.mse_y,atol=1e-9,rtol=6e-6)
        balances.append(float((q.mse_x-q.mse_y).abs().max()))
        print("Decomposition fold",j,len(q),flush=True)
    outputs=pd.concat(modal,ignore_index=True)
    probes=pd.concat(directions,ignore_index=True)
    OUT.mkdir(exist_ok=True)
    outputs.to_csv(OUT/"modal_leads.csv.gz",index=False,compression=GZIP)
    probes.to_csv(OUT/"direction_leads.csv.gz",index=False,compression=GZIP)
    names=["role","arm","step","component","lead"]
    v=["base","energy","alignment","utility","after"]
    t=outputs.groupby([*names,"file"],as_index=False)[v].mean().groupby(names,as_index=False)[v].mean()
    t.to_csv(OUT/"file_equal_components.csv",index=False)
    c=["cosine","ray_oracle","budget_projection","spatial_ceiling","relative_optimal"]
    x=probes.groupby([*names,"file"],as_index=False)[c].mean().groupby(names,as_index=False)[c].mean()
    x.to_csv(OUT/"file_equal_directions.csv",index=False)
    save(OUT,code=filestamp(__file__),data_code=filestamp(HERE/"boundary_data.py"),protocol=filestamp(HERE/"DIAGNOSTIC.md"),
         upstream=filestamp(NEAR/"receipt.json"),upstream_issues=proof["reference"],maximum_replay_difference=max(balances),
         new_native_denoises=0,new_confirmation_opened=0)
    print(t.query('role=="held" and arm=="parallel_raw" and step==384 and lead<=5').to_string(index=False),flush=True)


if __name__=="__main__":
    run()
