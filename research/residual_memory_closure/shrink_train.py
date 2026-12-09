"""Fit nested low-band and within-group detail maps with paired trajectory resampling."""
import numpy as np
import pandas as pd
import torch
from research.temporal_residual.data import OUT as MANIFEST
from research.temporal_residual.evaluation import origins
from research.residual_autoresearch.data import long_fit
from research.residual_autoresearch.window import Foundation,DifferentiableNative
from research.residual_autoresearch.measured import collect
from .common import OUT,SEEDS,MODELS,job,save_model,ck_name,sha,read
from .regional import Regional,cells
from .regional_train import evaluate


def file_weights(seed,fit,raw):
    names=[r["file"] for r in read(MANIFEST/"source-fit.json")["cases"]]
    ids=np.arange(len(raw)).reshape(-1,5)[:,[1,3]].reshape(-1)
    meta=origins("fit");initial=fit[0]
    for off in range(0,len(ids),8):
        ix=ids[off:off+8];n=len(ix);z=raw[ix,:,:20]
        for _ in range(9):
            assert torch.equal(initial[len(names):len(names)+n],z)
            names.extend(meta[i]["file"] for i in ix)
    assert len(names)==len(initial)
    files=np.unique(names);rng=np.random.default_rng(seed+95721)
    draw=rng.gamma(4.,.25,len(files));draw/=draw.mean()
    weights=dict(zip(files,draw))
    pd.DataFrame(dict(file=files,weight=draw,seed=seed)).to_csv(OUT/f"training-file-weights-{seed}.csv",index=False)
    return torch.tensor([weights[f] for f in names],device=initial.device,dtype=torch.float64)


@torch.no_grad()
def statistics(model,data,weights):
    _,h,b,p,_,y=data
    gram=torch.zeros(16,240,240,device=h.device,dtype=torch.float64)
    for i in range(0,len(h),4):
        s=slice(i,i+4);x,_=model.features(h[s],b[s],p[s]);t=cells(((y[s]-p[s])/.02).flatten(1,2))
        z=torch.cat([x,t],2).double()
        gram+=z.transpose(1,2)@(z*weights[s].repeat_interleave(128)[None,:,None])
    return gram


def ridge(gram,base,detail):
    device=gram.device;cols=torch.arange(200,device=device)
    high=(cols<120)&(cols%4!=0)
    keep=~high if detail is None else torch.ones_like(high)
    a=gram[:,:200,:200][:,keep][:,:,keep];b=gram[:,:200,200:][:,keep]
    diag=a.diagonal(dim1=1,dim2=2)
    # The numerical floor is set from the same low-band diagonals in every arm.
    lowdiag=gram[:,:200,:200].diagonal(dim1=1,dim2=2)[:,~high].mean(1,keepdim=True)
    mul=torch.ones(len(cols),device=device,dtype=gram.dtype)
    if detail is not None:mul[high]=detail
    penalty=base*(diag+.001*lowdiag)*mul[keep]+1e-7
    w=torch.zeros(16,200,40,device=device)
    w[:,keep]=torch.linalg.solve(a+torch.diag_embed(penalty),b).float()
    return w


@torch.no_grad()
def train(seed,fit,val,split,raw):
    names=[ck_name("direct",k,seed,32) for k in ("RLOW","RSHRINK")]
    if all((MODELS/(n+".pt")).exists() for n in names):return
    cfg=dict(task="direct",width=32,seed=seed,simple=SEEDS[seed],low_ridge=[.02,.12],
             detail_penalty=["disabled",1,16,256],bootstrap_shape=4,bootstrap_scale=.25)
    with job("NESTED-"+str(seed),"direct-RFULL","train",cfg) as stat:
        model=Regional("RSHRINK").cuda()
        weights=file_weights(seed,fit,raw);gram=statistics(model,fit,weights)
        base=evaluate(model,val,split);rows=[]
        def score(lam,detail,stage):
            w=ridge(gram,lam,detail);model.w.copy_(w)
            v=evaluate(model,val,split);metric=(v[1]/base[1]+v[3]/base[3])/2
            rows.append(dict(stage=stage,ridge=lam,detail="disabled" if detail is None else detail,
                             a_mse=v[0],a_dynamic=v[1],c_mse=v[2],c_dynamic=v[3],relative=metric))
            return metric,w
        choices=[(score(l,None,"coarse"),l) for l in cfg["low_ridge"]]
        ((best,w),lam)=min(choices,key=lambda x:x[0][0]);model.w.copy_(w)
        ck=save_model(model,names[0],seed,dict(cfg,kind="RLOW",ridge=lam,detail="disabled"))
        low_hash=sha(ck);best_w=w;best_detail="disabled"
        for detail in (1,16,256):
            v,w=score(lam,detail,"detail")
            if v<best:best=v;best_w=w;best_detail=detail
        model.w.copy_(best_w)
        ck=save_model(model,names[1],seed,dict(cfg,kind="RSHRINK",ridge=lam,detail=best_detail))
        pd.DataFrame(rows).to_csv(OUT/f"curve-nested-{seed}.csv",index=False)
        stat.update(result=names,sha256=[low_hash,sha(ck)],ridge=lam,detail=best_detail,validation=best)
        print(seed,lam,best_detail,best,flush=True)


def main():
    raw=long_fit()
    for seed in SEEDS:
        native=DifferentiableNative();base=Foundation("lttta",SEEDS[seed],native)
        with job("NSOURCE-"+str(seed),"RSOURCE-"+str(seed),"sampling",dict(seed=seed,simple=SEEDS[seed]),300) as stat:
            fit,_=collect("fit",base,raw);val,split=collect("validation",base,None);stat["calls"]=native.calls
        train(seed,fit,val,split,raw)
if __name__=="__main__":main()
