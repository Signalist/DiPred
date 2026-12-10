"""Run first-lead or matched parallel intervention under the locked mixed protocol."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from coverage_data import make_fold, open_pools
from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from innovation_assay import long_rows, measures
from score_innovation_assay import files, shared_clock
from score_phase_tangents import boot, gain
from spatial_model import SpatialCorrector
from stage_refinement_fields import filestamp
import train_coverage as original


HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
METHODS = ("first_weighted", "parallel")
KEYS = ["file","group","rate","origin","boundary","checkpoint","lead"]
METRICS = ("mse","first","early5","late5","mean","dynamic","lag1","lag4","energy")


def forward(net, pack, ix, recurrent):
    delta, states = net(pack["query"][ix],pack["scale"][ix],recurrent)
    return pack["base"][ix]+delta,delta,states


@torch.no_grad()
def inspect(net, pack, recurrent):
    chunks=[]
    for low in range(0,len(pack["base"]),8):
        ix=slice(low,low+8)
        pred,delta,_=forward(net,pack,ix,recurrent)
        chunks.append(torch.stack((original.risk(pred-pack["target"][ix]),original.risk(delta)),dim=-1).cpu())
    r=torch.cat(chunks)
    return dict(zip(("mse","first","early5","late5","energy"),
                    [*original.unpack_loss(r[...,0]).tolist(),float(r[...,1].mean())]))


def fit(pack, held, method, order, scale, steps, path):
    torch.manual_seed(original.SEED)
    net=SpatialCorrector(width=16).cuda()
    recurrent=method!="parallel"
    weights=torch.ones((4,20),device="cuda")
    if method=="first_weighted":
        weights[:2,0]=5
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.002)
    with torch.no_grad():
        uniform=SpatialCorrector(width=16).cuda()
        uniform.load_state_dict(net.state_dict())
        for mode in (True,False):
            prediction,delta,_=forward(uniform,pack,slice(0,2),mode)
            assert torch.count_nonzero(delta)==0
            torch.testing.assert_close(prediction,pack["base"][:2],rtol=0,atol=0)
    train=[]
    held_records=[dict(update=0,**inspect(net,held,recurrent))]
    fixed=[]
    kept={}
    start=perf_counter()
    for update,slot in enumerate(order,1):
        ids=torch.as_tensor(slot,device="cuda")
        opt.zero_grad(set_to_none=True)
        p,d,h=forward(net,pack,ids,recurrent)
        losses=original.risk(p-pack["target"][ids])
        objective=(losses*weights).sum()/(weights.sum()*scale)
        objective.backward()
        gradient=[original.gradient(block) for block in (net,net.spatial,net.cell,net.read)]
        if update==2:
            assert all(float(g)>0 for g in gradient)
        combined=torch.stack((objective,original.risk(d).mean(),h.var(),*gradient))
        assert torch.isfinite(combined).all()
        train.append([update,*original.unpack_loss(losses).detach().cpu().tolist(),*combined.detach().cpu().tolist()])
        opt.step()
        if update%64==0 or update in steps:
            held_records.append(dict(update=update,**inspect(net,held,recurrent)))
        if update in steps:
            with torch.no_grad():
                kept[update]=forward(net,held,slice(None),recurrent)[0].cpu()
            fixed.append(dict(update=update,**inspect(net,pack,recurrent)))
            if path is not None:
                path.mkdir(parents=True,exist_ok=True)
                torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},path/f"step{update}.pt")
    if path is not None:
        columns=["update","mse","first","early5","late5","weighted_objective","energy","state",
                 "gradient","encoder_gradient","cell_gradient","decoder_gradient"]
        pd.DataFrame(train,columns=columns).to_csv(path/"train.csv",index=False)
        pd.DataFrame(held_records).to_csv(path/"held_trace.csv",index=False)
        pd.DataFrame(fixed).to_csv(path/"fixed_train.csv",index=False)
        save(path,seed=original.SEED,method=method,training_windows=len(pack["base"]),slots_per_update=4,
             updates=len(order),fold_scale=scale,trainable_parameters=sum(p.numel() for p in net.parameters()),
             current_first_weight=float(weights[0,0]),recurrent=recurrent,elapsed_seconds=perf_counter()-start,
             new_confirmation_opened=0,new_native_denoises=0)
    return kept


def paired(raw, treatment):
    raw=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                   late5=raw.mse.where(raw.lead.ge(16)))
    rows=[]
    keep=[m for m in METRICS if m in raw.columns]
    for checkpoint,part in raw.groupby("checkpoint"):
        groups=[("full",part),*((f"rate{r}",v) for r,v in part.groupby("rate")),
                *((f"matched{r}",v) for r,v in shared_clock(part).groupby("rate"))]
        for clock,section in groups:
            metrics=keep if not clock.startswith("matched") else ("mse",)
            agg=files(section,["arm"],metrics)
            for metric in metrics:
                vals=agg[metric].unstack("arm")
                for a,b in ((treatment,"mixed_w16"),(treatment,"frozen_spatial"),("mixed_w16","frozen_spatial")):
                    if (vals[b].abs()>0).any():
                        rows.append(dict(checkpoint=checkpoint,clock=clock,metric=metric,arm=a,reference=b,
                                         **boot(vals[[a,b]],gain)))
    return pd.DataFrame(rows)


def run():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("method",choices=METHODS)
    a.add_argument("--smoke",action="store_true")
    args=a.parse_args()
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    helper=Support()
    prep=open_pools(helper)
    out=OUT/args.method
    all_rows=[]
    for group in sorted(prep[4]["meta"].group.unique()):
        pools,held,ledger,rows,sel,identity=make_fold(prep,helper,group)
        prior=original.OUT/str(int(group))
        lock=trusted(prior,"training_rows.csv")
        pd.testing.assert_frame_equal(pd.read_csv(prior/"training_rows.csv"),ledger,check_dtype=False)
        trusted(prior,"slots_mixed.csv")
        order=original.slots(ledger,original.STEPS)["mixed"]
        np.testing.assert_array_equal(order,pd.read_csv(prior/"slots_mixed.csv",header=None).to_numpy())
        assert (order[:,:2]<len(pools["current"]["base"])).all()
        assert (order[:,2:]>=len(pools["current"]["base"])).all()
        scale=float(original.risk(pools["current"]["target"]-pools["current"]["base"]).mean())
        assert scale==lock["fold_scale"]
        y,b=held["target"].cpu(),held["base"].cpu()
        if args.smoke:
            fit(pools["mixed"],held,args.method,order[:6],scale,(6,),None)
            print(args.method,"real smoke passed",int(group),flush=True)
            return
        folder=out/str(int(group))
        scores=fit(pools["mixed"],held,args.method,order,scale,original.STEPS,folder/"model")
        verified=trusted(prior,"leads.csv.gz")
        old=pd.read_csv(prior/"leads.csv.gz")
        known=old[old.arm.isin(("mixed_w16","frozen_spatial"))]
        prior_trial=original.OUT.parent.parent/"full_field"/"results"/"scores"/str(original.SEED)/"numeric_strong"
        trusted(prior_trial,"leads.csv.gz")
        f=pd.read_csv(prior_trial/"leads.csv.gz")
        source=f[f.arm.isin(("native","simple_refit"))&f.group.eq(group)&f.checkpoint.isin(original.STEPS)].copy()
        assert len(source)==2*len(y)*len(original.STEPS)*20
        mask=torch.ones_like(y[:,:1])
        newer=[]
        for step,p in scores.items():
            newer.append(long_rows(rows,original.SEED,"first_lead_credit",args.method,
                                   measures(y,p,mask,b,p-b)).assign(checkpoint=step))
            base=long_rows(rows,original.SEED,"first_lead_credit","frozen_spatial",
                           measures(y,b,mask,b,b-b)).assign(checkpoint=step)
            comparable=known[known.arm.eq("frozen_spatial")&known.checkpoint.eq(step)]
            q=base.merge(comparable,on=KEYS,validate="one_to_one")
            assert len(q)==len(base)==len(comparable)
            np.testing.assert_allclose(q.mse_x,q.mse_y,atol=2e-9,rtol=5e-6)
        batch=pd.concat((known,source,*newer),ignore_index=True)
        assert not batch.duplicated(KEYS+["arm"]).any()
        batch.to_csv(folder/"leads.csv.gz",index=False,compression=GZIP)
        save(folder,loss_scale=scale,data=identity,source=filestamp(prior/"receipt.json"),
             source_baseline=filestamp(prior_trial/"receipt.json"),new_confirmation_opened=0,new_native_denoises=0)
        all_rows.append(batch)
        print(args.method,"completed",int(group),flush=True)
    raw=pd.concat(all_rows,ignore_index=True)
    raw.to_csv(out/"leads.csv.gz",index=False,compression=GZIP)
    table=paired(raw,args.method)
    table.to_csv(out/"paired.csv",index=False)
    save(out,method=args.method,code=filestamp(__file__),protocol=filestamp(HERE/"PROTOCOL.md"),
         seed=original.SEED,folds=len(all_rows),updates=len(all_rows)*original.STEPS[-1],
         new_confirmation_opened=0,new_native_denoises=0)
    print(table.query('checkpoint==384 and clock=="full" and metric=="mse"').to_string(index=False),flush=True)


if __name__=="__main__":
    run()
