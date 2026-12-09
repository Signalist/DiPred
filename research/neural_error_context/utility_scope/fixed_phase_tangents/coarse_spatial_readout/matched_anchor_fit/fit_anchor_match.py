"""Matched-optimizer leave-group-out test of the numerical training reference."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from innovation_assay import long_rows, measures
from score_innovation_assay import files, shared_clock
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

from field_data import development
from spatial_model import SpatialCorrector
from train_full_field import OUT as FIELD_FIT, STEPS, draws, gradient, risk, unpack_loss


HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
SEED=42
STRONG="train_strong"
WEAK="train_midpoint"


def inputs(p,i):
    return dict(query=p["query"]["empty_recurrent"][i],base=p["center"][i],scale=p["scale"][i])


def forward(model,p,i):
    d,z=model(p["query"][i],p["scale"][i],True)
    return p["base"][i]+d,d,z


def fit(q,truth,y_scale,order,steps,job):
    torch.manual_seed(SEED)
    model=SpatialCorrector().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.002)
    with torch.no_grad():
        p,d,_=forward(model,q,slice(0,2))
        assert torch.count_nonzero(d)==0
        torch.testing.assert_close(p,q["base"][:2],rtol=0,atol=0)
    t0=perf_counter()
    notes,states=[],{}
    for step,j in enumerate(order,1):
        idx=torch.as_tensor(j,device="cuda")
        opt.zero_grad(set_to_none=True)
        p,d,z=forward(model,q,idx)
        metric=risk(p-truth[idx])
        (metric.mean()/y_scale).backward()
        g=torch.stack((gradient(model),gradient(model.spatial),gradient(model.cell),gradient(model.read)))
        support=torch.cat((unpack_loss(metric),torch.stack((risk(d).mean(),z.var())),g))
        assert torch.isfinite(support).all()
        if step==2:
            assert (g>0).all()
        notes.append([step,*support.detach().cpu().tolist()])
        opt.step()
        if step in steps:
            states[step]={nm:x.detach().cpu().clone() for nm,x in model.state_dict().items()}
    if job is not None:
        job.mkdir(exist_ok=True,parents=True)
        pd.DataFrame(notes,columns=["update","mse","first","early5","late5","energy","state","gradient",
                                    "encoder_gradient","state_gradient","decoder_gradient"]).to_csv(job/"train.csv",index=False)
        for step,model_state in states.items():
            torch.save(model_state,job/f"step{step}.pt")
        save(job,updates=len(order),seed=SEED,loss_scale=y_scale,training_windows=len(truth),
             elapsed=perf_counter()-t0,new_native_denoises=0,new_confirmation_opened=0)
    return states


@torch.no_grad()
def predict(packet,weights):
    model=SpatialCorrector().cuda()
    model.load_state_dict(weights)
    p,d,_=forward(model,packet,slice(None))
    return p.cpu(),d.cpu()


def paired(p):
    q=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16)))
    rows=[]
    pairs=((STRONG,"frozen_spatial"),(WEAK,"frozen_spatial"),(STRONG,WEAK),(STRONG,"earlier_source_training"),
           ("earlier_source_training","frozen_spatial"),("midpoint_replay","midpoint_spatial"))
    for step,g in q.groupby("checkpoint"):
        plans=[("full",g),*((f"rate{k}",v) for k,v in g.groupby("rate")),
               *((f"matched{k}",v) for k,v in shared_clock(g).groupby("rate"))]
        for label,u in plans:
            fields=("mse",) if label.startswith("matched") else ("mse","first","early5","late5","dynamic","mean_field","lag1","lag4")
            f=files(u,["arm"],fields)
            for metric in fields:
                w=f[metric].unstack("arm")
                for a,b in pairs:
                    rows.append(dict(checkpoint=step,clock=label,arm=a,reference=b,metric=metric,**boot(w[[a,b]],gain)))
    return pd.DataFrame(rows)


def score(strong,weak,held_meta,y,trained,steps):
    p0=strong["base"].cpu()
    p1=weak["base"].cpu()
    weights=torch.ones_like(y[:,:1])
    result=[]
    for step in steps:
        data={"frozen_spatial":(p0,p0),"midpoint_spatial":(p1,p1)}
        data[STRONG]=(predict(strong,trained[STRONG][step])[0],p0)
        data[WEAK]=(predict(strong,trained[WEAK][step])[0],p0)
        data["midpoint_replay"]=(predict(weak,trained[WEAK][step])[0],p1)
        for arm,(point,ref) in data.items():
            m=measures(y,point,weights,ref,point-ref)
            result.append(long_rows(held_meta,SEED,"numeric_group_out_matched_anchor",arm,m).assign(checkpoint=step))
    return pd.concat(result,ignore_index=True)


def run():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--smoke",action="store_true")
    opt=a.parse_args()
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    q=dict(development(Support()))
    m=q["strong"]["meta"]
    truth=q["strong"]["truth"]
    assert m.equals(q["midpoint"]["meta"]) and torch.equal(truth,q["midpoint"]["truth"])
    packs={STRONG:q["strong"],WEAK:q["midpoint"]}
    steps=[6] if opt.smoke else STEPS
    bank=[]
    for g,u in m.groupby("group"):
        held=u.index.to_numpy()
        rest=np.flatnonzero(m.group.ne(g).to_numpy())
        fit_meta=m.iloc[rest].reset_index(drop=True)
        assert g not in set(fit_meta.group) and not set(u.file)&set(fit_meta.file)
        y_scale=float(risk(truth[rest]-q["strong"]["center"][rest]).mean())
        order=draws(fit_meta,SEED,steps[-1])
        dest=None if opt.smoke else OUT/str(int(g))
        weight={a:fit(inputs(p,rest),truth[rest],y_scale,order,steps,
                       None if dest is None else dest/a) for a,p in packs.items()}
        regs=u[["file","group","origin","rate","boundary"]]
        records=score(inputs(q["strong"],held),inputs(q["midpoint"],held),regs,truth[held].cpu(),weight,steps)
        if opt.smoke:
            assert records.groupby(["file","origin","rate","arm"]).lead.nunique().eq(20).all()
            print(g,"true-window smoke passed",flush=True)
            return
        records.to_csv(dest/"leads.csv.gz",index=False,compression=GZIP)
        pd.DataFrame(order).to_csv(dest/"draws.csv",index=False,header=False)
        save(dest,held_group=int(g),source_groups=sorted(map(int,fit_meta.group.unique())),
             source_windows=len(rest),held_windows=len(held),shared_loss_scale=y_scale,
             new_native_denoises=0,new_confirmation_opened=0)
        bank.append(records)
        print(g,"scored both training references",flush=True)
    models=pd.concat(bank,ignore_index=True)
    base=FIELD_FIT/"scores"/str(SEED)/"numeric_strong"
    trusted(base,"leads.csv.gz")
    known=pd.read_csv(base/"leads.csv.gz")
    old=known[known.arm.eq("empty_recurrent")].assign(arm="earlier_source_training")
    mx=models[models.arm.eq("frozen_spatial")].merge(known[known.arm.eq("frozen_spatial")],
         on=["file","origin","rate","group","boundary","lead","checkpoint","seed"],validate="one_to_one")
    assert len(mx)==52*20*len(STEPS)
    np.testing.assert_allclose(mx.mse_x,mx.mse_y,rtol=5e-6,atol=6e-9)
    outcome=paired(pd.concat([models,old],ignore_index=True))
    outcome.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),protocol=filestamp(HERE/"PROTOCOL.md"),seed=SEED,
         base_prediction=filestamp(base/"receipt.json"),data=q["strong"]["hash"],
         new_native_denoises=0,new_confirmation_opened=0)
    print(outcome.query('clock=="full" and metric=="mse"').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
