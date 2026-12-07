"""Cross-fitted signed readout of future residuals from a native internal state."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from acquire import fingerprint,save
from acquire_poitiers import sha_file,write
from capture_bottleneck import ARCHIVE,GRID,ROOT,load
from observed_attention import rows as physical_rows
from ridge_data import FOLDS,fold_arrays
from sampling_context.score_context import boot,gain
from score_external import GZIP,METRICS
from spectral_phase_data import load as panels
from train_prefix import configure

RANK=24
REGULARIZATION=(.03,.003)
ARMS=("physical","physical_nonlinear","deep","deep_change","skip","deep_shift","history_only")
OUT=ROOT/"probe"
CONTROLS=(*ARMS,"frozen_base","native","simple_refit","strong_direct","full","fit_blend",
          "strict_full","empirical","fforma6")


def coarse(x):
    return F.avg_pool2d(x.flatten(1,2),4)


def settle(d):
    return d-d.mean(2,keepdim=True)


def flatten_grid(x):
    n,c,h,w=x.shape
    assert (h,w)==GRID
    return x.permute(0,2,3,1).reshape(-1,c)


@torch.no_grad()
def extract(x,history,proxy,base,pure,native,stage,rates):
    n=len(x)
    yy,xx=torch.meshgrid(torch.linspace(-1,1,GRID[0],device=x.device),torch.linspace(-1,1,GRID[1],device=x.device),indexing="ij")
    coords=torch.stack((xx,yy)).expand(n,-1,-1,-1)
    labels=rates.view(n,1,1,1).expand(n,1,*GRID).to(coords)
    past=[coarse(a) for a in (x,history,proxy)]
    hist=torch.cat((*past,coarse(pure),coords,labels),1)
    stage_vel=stage["clean"].flatten(1,2)
    torch.testing.assert_close(stage_vel[:,-40:],coarse(native),rtol=0,atol=5e-5)
    basic=torch.cat((*past,coarse(base),coords,labels,stage_vel),1)
    moments=torch.cat([coarse(a.square()) for a in (x,history,proxy,native,base)],1)
    dx=basic-basic.roll(1,-1)
    dy=basic-basic.roll(1,-2)
    nonlinear=torch.cat((moments,dx,dy,basic.square()),1)
    levels={k:stage[k].flatten(1,2) for k in ("deep","skip")}
    levels.update(deep_change=stage["deep"].diff(dim=1).flatten(1,2),deep_shift=levels["deep"].roll((2,4),(-2,-1)),
                  physical_nonlinear=nonlinear)
    return hist,basic,levels


def standard(train):
    mean=train.mean(0)
    std=(train-mean).square().mean(0).sqrt().clamp_min(1e-5)
    return mean,std


def normalize(a,stats):
    mean,std=stats
    return (a-mean)/std


def ridged(a,b,reg):
    m=a.T@a
    m.diagonal().add_(len(a)*reg)
    return torch.linalg.solve(m,a.T@b)


def fingerprint_features(f, context, fit, reg):
    train=flatten_grid(f[fit]).double()
    stats=standard(train)
    train=normalize(train,stats)
    weights=ridged(context,train,reg)
    innovation=train-context@weights
    covariance=innovation.T@innovation/len(innovation)
    u,s=torch.linalg.eigh(covariance)
    assert u[-RANK]>1e-7
    projection=s[:,-RANK:]/u[-RANK:].sqrt()
    return dict(stats=stats,weights=weights,projection=projection,
                retained=float(u[-RANK:].sum()/u.clamp_min(0).sum()),residual_fraction=float(innovation.square().mean()))


def innovations(f,context,state):
    z=normalize(flatten_grid(f).double(),state["stats"])
    return (z-context@state["weights"])@state["projection"]


def fit_arm(hist,physical,levels,y,ids,arm,reg):
    source=hist if arm=="history_only" else physical
    raw=flatten_grid(source[ids]).double()
    stats=standard(raw)
    design=normalize(raw,stats)
    state=dict(inputs=stats)
    if arm in levels:
        state["feature"]=fingerprint_features(levels[arm],design,ids,reg)
        design=torch.cat((design,innovations(levels[arm][ids],design,state["feature"])),1)
    target=flatten_grid(coarse(y[ids])).double()
    state["intercept"]=target.mean(0)
    state["coefficients"]=ridged(design,target-state["intercept"],reg)
    return state


def infer(hist,physical,levels,state,arm):
    source=hist if arm=="history_only" else physical
    design=normalize(flatten_grid(source).double(),state["inputs"])
    if "feature" in state:
        design=torch.cat((design,innovations(levels[arm],design,state["feature"])),1)
    update=(design@state["coefficients"]+state["intercept"]).reshape(len(source),*GRID,2,20)
    update=settle(update.permute(0,3,4,1,2)).float()
    return update.repeat_interleave(4,-1).repeat_interleave(4,-2)


def on_cpu(state):
    return {k:(v.cpu() if torch.is_tensor(v) else tuple(x.cpu() for x in v) if isinstance(v,tuple)
               else on_cpu(v) if isinstance(v,dict) else v) for k,v in state.items()}


def score(raw):
    a=raw[(raw.rate.eq(1)&raw.lead.mod(2).eq(0))|(raw.rate.eq(2)&raw.lead.le(10))].copy()
    a["physical_lead"]=np.where(a.rate.eq(1),a.lead//2,a.lead)
    assert a.groupby(["modality","file","boundary","arm","regularization","physical_lead"]).rate.nunique().eq(2).all()
    a.to_csv(OUT/"shared_leads.csv.gz",index=False,compression=GZIP)
    pairs=[]
    for scope,table,metrics in (("all",raw,METRICS),("common_time",a,("mse",))):
        for (d,reg,rate),x in pd.concat((table,table.assign(rate=0))).groupby(["modality","regularization","rate"]):
            for metric in metrics:
                file_scores=x.groupby(["group","file","arm"])[metric].mean().unstack()
                assert len(file_scores)==16
                for arm in ("deep","deep_change","skip","deep_shift","coarse_oracle","physical","physical_nonlinear","history_only"):
                    for ref in CONTROLS if arm in ("deep","deep_change") else ("frozen_base","physical"):
                        if arm==ref:
                            continue
                        pairs.append(dict(domain=d,regularization=reg,rate=rate,scope=scope,metric=metric,arm=arm,
                                          reference=ref,**boot(file_scores[[arm,ref]],gain)))
    q=pd.DataFrame(pairs)
    q.to_csv(OUT/"paired.csv",index=False)
    print(q.query("rate==0 and regularization==0.03 and scope=='all' and metric in ['mse','dynamic'] and reference in ['frozen_base','physical','deep_shift']")[
           ["domain","metric","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


@torch.no_grad()
def run(reuse_scores=False):
    configure()
    torch.set_num_threads(4)
    if reuse_scores:
        score(pd.read_csv(OUT/"physical_leads.csv.gz"))
        return
    OUT.mkdir(exist_ok=True)
    archive,proof=panels()
    data=[]
    scopes=[]
    fits=0
    for domain,p in archive.items():
        bank=load(domain)
        assert bank["observations"]==[fingerprint(r) for r in p.x.cpu()]
        assert all(all(a[k]==b[k] for k in ("file","origin","rate","boundary")) for a,b in zip(bank["rows"],p.rows))
        r=torch.tensor([x["rate"] for x in p.rows],device=p.x.device)
        stage={k:bank[k].cuda() for k in ("deep","skip","clean")}
        hist,q,levels=extract(p.x,p.history,p.proxy,p.base,p.pure,p.native,stage,r)
        for fold,group in enumerate(FOLDS):
            fit,held=fold_arrays(p.rows,group)
            assert not ({p.rows[j]["file"] for j in fit}&{p.rows[j]["file"] for j in held})
            labels=[p.rows[j] for j in held]
            target=p.target[held].cpu()
            meta=SimpleNamespace(target=target,rows=labels,mask=torch.ones_like(target[:,0],dtype=torch.bool))
            error=p.target-p.base
            top=settle(coarse(error[held]).unflatten(1,(2,20))).repeat_interleave(4,-1).repeat_interleave(4,-2).cpu()
            for reg in REGULARIZATION:
                params={}
                predictions={a:p.refs[a][held] for a in CONTROLS if a in p.refs}
                predictions["coarse_oracle"]=p.base[held].cpu()+top
                for arm in ARMS:
                    y=p.target-p.pure if arm=="history_only" else error
                    result=fit_arm(hist,q,levels,y,fit,arm,reg)
                    u=infer(hist[held],q[held],{k:v[held] for k,v in levels.items()},result,arm).cpu()
                    assert torch.isfinite(u).all() and u.mean(2).abs().max()<1e-6
                    centre=(p.pure if arm=="history_only" else p.base)[held].cpu()
                    predictions[arm]=centre+u
                    marker=dict(domain=domain,fold=fold,arm=arm,regularization=reg,n_fit=len(fit),n_held=len(held),
                                parameters=result["coefficients"].numel()+result["intercept"].numel(),
                                feature_residual_fraction=result.get("feature",{}).get("residual_fraction"),
                                retained_fraction=result.get("feature",{}).get("retained"),
                                increment_energy=float(u.square().mean()),
                                held_alignment=float((u*(target-centre)).mean()))
                    scopes.append(marker)
                    params[arm]=on_cpu(result)
                    fits+=1
                save(params,OUT/f"readouts_{domain}_{fold}_{reg:g}.pt")
                physical=physical_rows(meta,predictions,0,0)
                for j,item in enumerate(physical):
                    data.append(dict(item,regularization=reg,modality=domain,fold=fold,
                                     boundary=labels[j//20%len(held)]["boundary"]))
            print(domain,fold,"scored",flush=True)
    raw=pd.DataFrame(data)
    identity=["modality","file","rate","origin","regularization","arm"]
    assert not raw.duplicated([*identity,"lead"]).any() and raw.groupby(identity).lead.nunique().eq(20).all()
    raw=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),late5=raw.mse.where(raw.lead.ge(16)))
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(scopes).to_csv(OUT/"readout_stats.csv",index=False)
    score(raw)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),issue=sha_file(ARCHIVE),targets=proof,rank=RANK,
          penalties=list(REGULARIZATION),number_of_fits=fits,rows=len(raw),new_denoises=0,
          products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rescore",action="store_true")
    run(parser.parse_args().rescore)
