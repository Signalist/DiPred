"""Vary sampling density while keeping the same observed support endpoints."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file,write
from episode_data import Support
from fit_clock_support import LOCK as PRIOR,OUT as FIT,ROOT,SEED,STEPS,pack_by_modality,predict,train
from fit_smoother import pattern
from issue_centres import observed
from observed_attention import rows as measure
from physical_data import load
from physical_inputs import CUTS
from ridge_data import FOLDS,SCALE,fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from score_external import GZIP,METRICS
from train_prefix import configure

OUT=ROOT/"density"
LOCK=OUT/"definition.json"
ARMS=("dense","dense_mispaired","dense_absolute")
OLD=("physical","frame","mistimed","zero_native")
REFERENCES=(*ARMS[1:],*OLD,"frozen_base","zero_native_total","native","simple_refit","strong_direct","full","strict_full")


@torch.no_grad()
def observed_dense(x,rates,helper):
    v=torch.where(rates.view(-1,1,1,1,1)==1,x[:,:,1::2],x[:,:,-10:]).contiguous()
    tags=[]
    errors=[]
    observations=[]
    for cut in CUTS:
        sparse=v[:,:,:cut].contiguous()
        y=v[:,:,cut:cut+4]
        est=torch.empty_like(y)
        fast=(rates==1).nonzero().flatten()
        slow=(rates==2).nonzero().flatten()
        if len(fast):
            dx=x[fast,:,1:2*cut].contiguous()
            assert torch.equal(dx[:,:,::2],sparse[fast])
            est[fast]=helper.ff(dx)[:,:,1:8:2]
        if len(slow):
            est[slow]=helper.ff(sparse[slow].contiguous())[:,:,:4]
        last=sparse[:,:,-1:]
        origin=sparse[:,:,:1]
        last_delta=sparse[:,:,-2:-1]
        planned=est-torch.cat((last,est[:,:,:-1]),2)
        tags.append(torch.cat([((q)/SCALE).asinh() for q in (est-last,(last-origin).expand_as(est),
                                                   (last-last_delta).expand_as(est),planned)],dim=1))
        errors.append(((y-est)/SCALE).asinh())
        observations.append((y-est).square().mean((1,2,3,4)))
    f=lambda array:F.avg_pool3d(torch.cat(array,dim=2),(1,2,2))
    return f(tags),f(errors),torch.stack(observations,dim=1)


def prepare():
    panels,details,proof=load()
    source=Support()
    records=[]
    for domain,p in panels.items():
        raw,_=observed(domain)
        x=raw["x"].cuda()
        common=p.inputs["physical"]
        rate=common[-1]
        pieces=[observed_dense(x[j:j+8].contiguous(),rate[j:j+8],source) for j in range(0,len(x),8)]
        k,e,mse=[torch.cat([u[i] for u in pieces]) for i in range(3)]
        slow=rate==2
        assert torch.allclose(k[slow],common[1][slow],atol=1e-6,rtol=0)
        assert torch.allclose(e[slow],common[2][slow],atol=1e-6,rtol=0)
        controls={"dense":e,"dense_mispaired":e.unflatten(2,(2,4)).flip(3).flatten(2,3),"dense_absolute":e.abs()}
        p.inputs.update({key:(common[0],k,value,common[3],rate) for key,value in controls.items()})
        for row,v in zip(p.rows,mse.cpu().tolist()):
            records.append(dict(domain=domain,**{k:row[k] for k in ("file","rate","origin","boundary","group")},
                                cutoff4_mse=v[0],cutoff6_mse=v[1]))
    return panels,details,proof,pd.DataFrame(records)


def summarize(raw):
    shared=raw[(raw.rate.eq(1)&raw.lead.mod(2).eq(0))|(raw.rate.eq(2)&raw.lead.le(10))]
    z=[]
    for scope,data,metrics in (("all",raw,METRICS),("shared",shared,("mse",))):
        for (mod,rate,step),t in pd.concat((data,data.assign(rate=0))).groupby(["modality","rate","checkpoint"]):
            for metric in metrics:
                p=t.groupby(["group","file","arm"])[metric].mean().unstack()
                assert len(p)==16
                for against in REFERENCES:
                    z.append(dict(domain=mod,scope=scope,rate=rate,checkpoint=step,metric=metric,arm="dense",reference=against,
                                  **boot(p[["dense",against]],gain)))
    result=pd.DataFrame(z)
    result.to_csv(OUT/"paired.csv",index=False)
    print(result.query('rate==0 and checkpoint==320 and metric in ["mse","dynamic"] and reference in ["dense_mispaired","dense_absolute","physical","frame","frozen_base"]')
          [["domain","scope","metric","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    panels,meta,check,aux=prepare()
    definition=dict(code=sha_file(__file__),base=sha_file(PRIOR),primary=sha_file(FIT/"screen"/"receipt.json"),seed=SEED,
                    steps=list(STEPS),protocol=sha_file(ROOT/"DENSITY.md"),common=check,targets=meta,arms=list(ARMS))
    if LOCK.exists():
        assert read_json(LOCK)==definition
    else:
        write(LOCK,definition)
    aux.to_csv(OUT/"auxiliary_observed_mse.csv",index=False)
    results=[]
    for i,g in enumerate(FOLDS):
        groups={k:fold_arrays(p.rows,g) for k,p in panels.items()}
        fit={k:r[0] for k,r in groups.items()}
        order=pattern(tuple(len(j) for j in fit.values()),SEED,"mixed")
        for arm in ARMS:
            sets=pack_by_modality(panels,fit,arm)
            train(*sets,order,OUT/f"{i}_{arm}",SEED)
        for domain,p in panels.items():
            test=groups[domain][1]
            y=p.y[test].cpu()
            context=SimpleNamespace(rows=[p.rows[j] for j in test],target=y,mask=torch.ones_like(y[:,0],dtype=torch.bool))
            base=p.base[test].cpu()
            for step in STEPS:
                forecasts={k:v[test] for k,v in p.refs.items()}
                for name in (*ARMS,*OLD):
                    path=OUT/f"{i}_{name}" if name in ARMS else FIT/"screen"/f"{i}_{SEED}_{name}"
                    delta=predict(tuple(t[test] for t in p.inputs[name]),path,step)
                    forecasts[name]=base+delta
                    if name=="zero_native":
                        forecasts["zero_native_total"]=p.zero[test].cpu()+delta
                results.extend(dict(r,modality=domain,boundary=context.rows[j//20%len(test)]["boundary"])
                               for j,r in enumerate(measure(context,forecasts,SEED,step)))
        print("dense fold",i,"scored",flush=True)
    raw=pd.DataFrame(results)
    id=["file","modality","origin","rate","arm","checkpoint"]
    assert not raw.duplicated([*id,"lead"]).any() and raw.groupby(id).lead.nunique().eq(20).all()
    raw=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),late5=raw.mse.where(raw.lead.ge(16)))
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    summarize(raw)
    writes={p.parent.name:sha_file(p) for p in OUT.glob("*/receipt.json")}
    write(OUT/"receipt.json",dict(lock=sha_file(LOCK),rows=len(raw),models=len(writes),updates=len(writes)*STEPS[-1],
          new_denoises=0,fits=writes,products={p.name:sha_file(p) for p in OUT.glob("*.csv*")}))


if __name__=="__main__":
    main()
