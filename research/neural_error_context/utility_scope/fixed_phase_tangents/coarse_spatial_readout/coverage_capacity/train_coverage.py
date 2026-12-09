"""Reynolds-group-held capacity and source-coverage factorial on a fixed spatial reference."""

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
from stage_refinement_fields import filestamp

from coverage_data import make_fold, open_pools
from spatial_model import SpatialCorrector
from train_full_field import OUT as FIELD_FIT, STEPS, draws, gradient, risk, unpack_loss


HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
SEED=42
METHODS={
    "current_w16":("current",16),
    "current_w8":("current",8),
    "mixed_w16":("mixed",16),
    "mixed_w8":("mixed",8),
    "old_w16":("old",16),
}


def forward(net,q,idx):
    d,h=net(q["query"][idx],q["scale"][idx],True)
    return q["base"][idx]+d,d,h


@torch.no_grad()
def observe(net,packet):
    parts=[]
    for lo in range(0,len(packet["base"]),8):
        ix=slice(lo,lo+8)
        p,d,h=forward(net,packet,ix)
        parts.append(torch.stack((risk(p-packet["target"][ix]),risk(d)),dim=-1).cpu())
    metric=torch.cat(parts)
    lead=unpack_loss(metric[...,0]).numpy()
    return dict(mse=float(lead[0]),first=float(lead[1]),early5=float(lead[2]),late5=float(lead[3]),
                correction_energy=float(metric[...,1].mean()))


def slots(ledger,steps):
    old=ledger[ledger.pool.eq("old")].reset_index(drop=True)
    now=ledger[ledger.pool.eq("current")].reset_index(drop=True)
    a,b=(draws(data,SEED,steps[-1]) for data in (now,old))
    c=np.column_stack((a[:,:2],b[:,:2]+len(now)))
    assert (c[:,:2]<len(now)).all() and (c[:,2:]>=len(now)).all()
    return dict(current=a,old=b,mixed=c)


def fit(packet,held,width,order,scale,steps,folder):
    torch.manual_seed(SEED)
    model=SpatialCorrector(width=width).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.002)
    zero,step_delta,_=forward(model,packet,slice(0,2))
    assert torch.count_nonzero(step_delta)==0
    torch.testing.assert_close(zero,packet["base"][:2],atol=0,rtol=0)
    tr,va,snapshots=[],[dict(update=0,**observe(model,held))],{}
    before=perf_counter()
    for step,pick in enumerate(order,1):
        ids=torch.as_tensor(pick,device="cuda")
        optimizer.zero_grad(set_to_none=True)
        y,d,s=forward(model,packet,ids)
        objective=risk(y-packet["target"][ids])
        (objective.mean()/scale).backward()
        g=torch.stack((gradient(model),gradient(model.spatial),gradient(model.cell),gradient(model.read)))
        if step==2:
            assert (g>0).all()
        raw=torch.cat((unpack_loss(objective),torch.stack((risk(d).mean(),s.var())),g))
        assert torch.isfinite(raw).all()
        tr.append([step,*raw.detach().cpu().tolist()])
        optimizer.step()
        if step in steps or step%64==0:
            va.append(dict(update=step,**observe(model,held)))
        if step in steps:
            with torch.no_grad():
                snapshots[step]=dict(prediction=forward(model,held,slice(None))[0].cpu(),
                    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                    train=observe(model,packet))
    if folder is not None:
        folder.mkdir(exist_ok=True,parents=True)
        pd.DataFrame(tr,columns=["update","mse","first","early5","late5","energy","state","gradient",
               "encoder_gradient","cell_gradient","decoder_gradient"]).to_csv(folder/"train.csv",index=False)
        pd.DataFrame(va).to_csv(folder/"held_trace.csv",index=False)
        pd.DataFrame([dict(update=k,**v["train"]) for k,v in snapshots.items()]).to_csv(folder/"fixed_train.csv",index=False)
        for step,artifact in snapshots.items():
            torch.save(artifact["state"],folder/f"step{step}.pt")
        save(folder,seed=SEED,width=width,trainable_parameters=sum(x.numel() for x in model.parameters()),
             training_windows=len(packet["base"]),updates=len(order),fold_scale=scale,
             elapsed_seconds=perf_counter()-before,new_native_denoises=0,new_confirmation_opened=0)
    return {k:v["prediction"] for k,v in snapshots.items()}


def score(held,test,steps,models):
    points=[]
    y=held["target"].cpu()
    b=held["base"].cpu()
    mask=torch.ones_like(y[:,:1])
    for s in steps:
        for arm,p in {"frozen_spatial":b,**{k:v[s] for k,v in models.items()}}.items():
            m=measures(y,p,mask,b,p-b)
            points.append(long_rows(test,SEED,"numeric_coverage_capacity",arm,m).assign(checkpoint=s))
    r=pd.concat(points,ignore_index=True)
    assert r.groupby(["file","group","rate","origin","checkpoint","arm"]).lead.nunique().eq(20).all()
    return r


def run():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--smoke",action="store_true")
    opt=a.parse_args()
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    helper=Support()
    prep=open_pools(helper)
    now=prep[4]["meta"]
    steps=(6,) if opt.smoke else STEPS
    all_=[]
    for g in sorted(now.group.unique()):
        pool,held,ledger,rows,selection,info=make_fold(prep,helper,g)
        order=slots(ledger,steps)
        scale=float(risk(pool["current"]["target"]-pool["current"]["base"]).mean())
        job=None if opt.smoke else OUT/str(int(g))
        methods=("current_w8","mixed_w16") if opt.smoke else METHODS
        chosen={}
        for arm in methods:
            typ,width=METHODS[arm]
            chosen[arm]=fit(pool[typ],held,width,order[typ],scale,steps,None if job is None else job/arm)
            print(g,arm,"trained",flush=True)
        p=score(held,rows,steps,chosen)
        if opt.smoke:
            print(g,"real end-to-end smoke passed",info,flush=True)
            return
        p.to_csv(job/"leads.csv.gz",index=False,compression=GZIP)
        ledger.to_csv(job/"training_rows.csv",index=False)
        for pool_type,w in order.items():
            pd.DataFrame(w).to_csv(job/f"slots_{pool_type}.csv",index=False,header=False)
        rows.assign(source_row=selection["held"]).to_csv(job/"held_rows.csv",index=False)
        save(job,**info,fold_scale=scale,held_windows=len(rows),training_windows={k:len(v["query"]) for k,v in pool.items()},
             new_native_denoises=0,new_confirmation_opened=0)
        all_.append(p)
    baseline=FIELD_FIT/"scores"/str(SEED)/"numeric_strong"
    trusted(baseline,"leads.csv.gz")
    old=pd.read_csv(baseline/"leads.csv.gz")
    new=pd.concat(all_,ignore_index=True)
    keys=["file","group","rate","origin","boundary","seed","checkpoint","lead"]
    joined=new[new.arm.eq("frozen_spatial")].merge(old[old.arm.eq("frozen_spatial")],on=keys,validate="one_to_one")
    assert len(joined)==52*20*len(STEPS)
    np.testing.assert_allclose(joined.mse_x,joined.mse_y,rtol=6e-6,atol=7e-9)
    save(OUT,code=filestamp(__file__),data_code=filestamp(HERE/"coverage_data.py"),
         protocol=filestamp(HERE/"PROTOCOL.md"),strong_reference=filestamp(baseline/"receipt.json"),
         source_groups=sorted(map(int,now.group.unique())),folds=len(all_),
         new_native_denoises=0,new_confirmation_opened=0)
    print("all group-held MSE checked against the original spatial point",flush=True)


if __name__=="__main__":
    run()
