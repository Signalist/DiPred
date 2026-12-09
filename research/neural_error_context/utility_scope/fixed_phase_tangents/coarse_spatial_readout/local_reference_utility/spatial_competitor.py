"""Fit a source-only spatial combination and compare it with adaptive heads."""

import argparse
from pathlib import Path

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

from local_corrector import assemble, expand, observed_features, pool
from reference_data import current, measured, numerical_anchors, slices, unchecked_numeric


HERE=Path(__file__).resolve().parent
ROOT=HERE/"results"
OUT=HERE/"spatial_competitor"
REGULARIZATION=.25
LINEAR_SHRINKAGE=.05
LINEAR=("linear_raw","linear_signed","linear_shifted")


@torch.no_grad()
def fits(source):
    history,anchor,truth=(v.cuda() for v in (source.history,source.anchor,source.target))
    d=anchor-history
    patch_a=pool(((truth-history)*d).sum(1,keepdim=True))
    patch_norm=pool(d.square().sum(1,keepdim=True))
    rates=source.meta.rate.to_numpy()
    result={}
    for rate in sorted(set(rates)):
        i=np.flatnonzero(rates==rate)
        rows=source.meta.iloc[i]
        w=torch.as_tensor(rows.file.map(1/rows.file.value_counts()).to_numpy(),device=d.device,dtype=d.dtype)
        w=w.reshape(-1,1,1,1,1)
        a=(patch_a[i]*w).sum(0,keepdim=True)
        n=(patch_norm[i]*w).sum(0,keepdim=True)
        q=(a.sum((3,4),keepdim=True)/n.sum((3,4),keepdim=True).clamp_min(1e-9)).clamp(0,1)
        ridge=REGULARIZATION*n.mean((3,4),keepdim=True)
        u=((a+ridge*q)/(n+ridge).clamp_min(1e-9)).clamp(0,1)
        result[int(rate)]=u.cpu()
    return result


def flatten(x):
    return x.movedim(1,-1).reshape(-1,x.shape[1]).double()


@torch.no_grad()
def design(packet,helper):
    obs,b,h,a=[v.cuda() for v in (packet.obs,packet.native,packet.history,packet.anchor)]
    rate=torch.as_tensor(packet.meta.rate.to_numpy(),device=obs.device)
    tensors=assemble(obs,b,h,a,rate,observed_features(obs,rate,helper))
    q=tensors["query"]
    e=tensors["backtest"]
    height,width=q.shape[-2:]
    grid=torch.meshgrid(torch.linspace(-1,1,height,device=q.device),
                        torch.linspace(-1,1,width,device=q.device),indexing="ij")
    xy=torch.stack(grid)[None,:,None].expand(len(q),-1,q.shape[2],-1,-1)
    raw=torch.cat((q,xy),dim=1)
    return {"linear_raw":raw,"linear_signed":torch.cat((raw,e),dim=1),
            "linear_shifted":torch.cat((raw,e.roll((max(1,height//4),max(1,width//2)),dims=(-2,-1))),dim=1)}


@torch.no_grad()
def train_regression(p,helper):
    features=design(p,helper)
    h,a,y=(q.cuda() for q in (p.history,p.anchor,p.target))
    d=a-h
    useful=pool(((y-h)*d).sum(1,keepdim=True))
    energy=pool(d.square().sum(1,keepdim=True))
    weight=p.meta.file.map(1/p.meta.file.value_counts()).to_numpy()
    w=torch.as_tensor(weight,device=d.device,dtype=torch.float64)[:,None,None,None,None]
    fitted={}
    for arm,q in features.items():
        u=flatten(q)
        mean,std=u.mean(0),u.std(0,unbiased=False).clamp_min(1e-4)
        scaled=((u-mean)/std).clamp(-4,4)
        mat=torch.cat((torch.ones_like(scaled[:,:1]),scaled),dim=1)
        weighted=flatten(energy*w)
        response=flatten(useful*w)
        reg=torch.eye(mat.shape[1],device=d.device,dtype=torch.float64)
        reg[0,0]=0
        coef=torch.linalg.solve(mat.T@(weighted*mat)+LINEAR_SHRINKAGE*weighted.sum()*reg,
                               mat.T@response)
        fitted[arm]=(mean.cpu(),std.cpu(),coef.cpu())
    return fitted


@torch.no_grad()
def apply_regression(p,helper,weights):
    q=design(p,helper)
    out={}
    for name,items in weights.items():
        mean,std,coef=(a.cuda() for a in items)
        u=((flatten(q[name])-mean)/std).clamp(-4,4)
        a=(u@coef[1:]+coef[:1]).reshape(len(p.obs),1,*q[name].shape[2:]).clamp(0,1).float().cpu()
        out[name]=p.history+expand(a)*(p.anchor-p.history)
    return out


def offset(p,gates):
    gain_field=torch.cat([gates[int(r)] for r in p.meta.rate])
    return p.history+expand(gain_field)*(p.anchor-p.history)


def summarize(data):
    q=data.assign(first=data.mse.where(data.lead.eq(1)),early5=data.mse.where(data.lead.le(5)),
                  late5=data.mse.where(data.lead.ge(16)))
    rows=[]
    for (scope,step),t in q.groupby(["scope","checkpoint"]):
        clocks=[("full",t),*((f"rate{k}",a) for k,a in t.groupby("rate")),
                *((f"matched{k}",a) for k,a in shared_clock(t).groupby("rate"))]
        for clock,p in clocks:
            columns=("mse",) if clock.startswith("matched") else ("mse","dynamic","mean_field","lag1","lag4","first","early5","late5")
            f=files(p,["arm"],columns)
            for metric in columns:
                m=f[metric].unstack("arm")
                cases=[(x,"source_local") for x in ("local_raw","local_signed","projected_residual","parallel_direct")]
                cases.extend(("source_local",x) for x in ("native_anchor","source_lead","source_constant","known_inherited","older_strong","full_ensemble"))
                cases.extend((x,k) for x in LINEAR for k in ("source_local","native_anchor","known_inherited","older_strong","ordinary_ridge"))
                cases.extend((("linear_signed","linear_raw"),("linear_signed","linear_shifted")))
                for a,b in cases:
                    if a in m and b in m:
                        rows.append(dict(scope=scope,checkpoint=step,clock=clock,metric=metric,arm=a,reference=b,**boot(m[[a,b]],gain)))
    return pd.DataFrame(rows)


def run():
    setup()
    torch.set_num_threads(4)
    mm=measured()
    source={"numeric":unchecked_numeric("fit"),"measured":mm["source_new"]}
    sets=dict(old_numeric=numerical_anchors(unchecked_numeric("source_held"),False),current_numeric=current(Support()),
              measured_original=mm["measured_original"],measured_expanded=mm["measured_expanded"])
    trusted(ROOT,"fits_and_holds.csv")
    roster=pd.read_csv(ROOT/"fits_and_holds.csv",dtype={"fit_id":str})
    saved={}
    helper=Support()
    out=[]
    verified={}
    for _,r in roster.iterrows():
        key=(r.source_domain,r.fit_id)
        folder=ROOT/"fits"/r.source_domain/r.fit_id
        if key not in saved:
            trusted(folder,"training_rows.csv")
            train=pd.read_csv(folder/"training_rows.csv")
            selected=slices(source[r.source_domain],train.source_row.to_numpy())
            assert selected.meta.file.tolist()==train.file.tolist()
            if r.source_domain=="numeric":
                selected=numerical_anchors(selected,True)
            saved[key]=(fits(selected),train_regression(selected,helper))
            verified["/".join(key)]=filestamp(folder/"receipt.json")
        p=sets[r.scope]
        ix=np.flatnonzero(p.meta.group.eq(r.group))
        held=slices(p,ix)
        assert len(ix)==r.rows
        coefficients,regressed=saved[key]
        forecasts={"source_local":offset(held,coefficients),**apply_regression(held,helper,regressed)}
        y,a=held.target,held.anchor
        for arm,predicted in forecasts.items():
            scores=long_rows(held.meta,42,r.scope,arm,measures(y,predicted,torch.ones_like(y[:,:1]),a,predicted-a))
            out.extend(scores.assign(checkpoint=step) for step in (128,384))
    OUTPUT=pd.concat(out,ignore_index=True)
    OUT.mkdir(exist_ok=True)
    OUTPUT.to_csv(OUT/"leads.csv.gz",index=False,compression=GZIP)
    torch.save({"/".join(k):v for k,v in saved.items()},OUT/"source_coefficients.pt")
    trusted(ROOT,"leads.csv.gz")
    measured_=pd.read_csv(ROOT/"leads.csv.gz")
    final=pd.concat((OUTPUT,measured_),ignore_index=True)
    pairs=summarize(final)
    pairs.to_csv(OUT/"paired.csv",index=False)
    save(OUT,source_shrinkage=REGULARIZATION,linear_shrinkage=LINEAR_SHRINKAGE,
         training_identities=verified,code=filestamp(__file__),
         optimizer_updates=0,new_native_denoises=0,new_confirmation_opened=0)
    print(pairs.query('checkpoint==384 and clock=="full" and metric=="mse"').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
