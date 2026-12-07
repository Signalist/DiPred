"""Test a matched nonlinear decoder for the signed deep-stage innovation."""
import csv

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from acquire_poitiers import sha_file,write
from capture_bottleneck import ARCHIVE,GRID,ROOT,load
from latent_probe import (RANK,coarse,extract,fingerprint_features,flatten_grid,innovations,
                          normalize,settle,standard)
from observed_attention import rows as physical_rows
from ridge_data import FOLDS,SCALE,fold_arrays
from sampling_context.score_context import boot,gain
from score_external import GZIP,METRICS
from spectral_phase_data import load as panels
from train_prefix import configure
from types import SimpleNamespace

OUT=ROOT/"neural"
ARMS=("zero","physical_aug","deep_change","deep_change_shift")
STEPS=(64,160)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial=nn.Conv2d(RANK+8,16,3,padding=1)
        self.mix=nn.Conv2d(16,12,3,padding=1)
        self.query=nn.Conv3d(6,12,3,padding=1)
        self.local=nn.Conv3d(24,12,3,padding=1)
        self.head=nn.Conv3d(12,2,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self,condition,extra,query):
        z=F.silu(self.spatial(torch.cat((condition,extra),1)))
        z=F.silu(self.mix(z)).unsqueeze(2).expand(-1,-1,20,-1,-1)
        now=F.silu(self.query(query))
        y=self.head(now+F.silu(self.local(torch.cat((z,now),1))))*SCALE
        return settle(y).repeat_interleave(4,-1).repeat_interleave(4,-2),z


def context(p):
    x=coarse(p.x).unflatten(1,(2,20))
    static=torch.cat((x.mean(2),x.std(2),x[:,:,-1],x[:,:,-1]-x[:,:,-5]),1)/SCALE
    query=torch.cat(tuple(coarse(v).unflatten(1,(2,20)) for v in (p.native,p.base,p.history)),1)/SCALE
    return static,query


@torch.no_grad()
def condition_maps(p,archive,fit):
    r=torch.tensor([x["rate"] for x in p.rows],device=p.x.device)
    _,common,z=extract(p.x,p.history,p.proxy,p.base,p.pure,p.native,archive,r)
    normalized=normalize(flatten_grid(common).double(),standard(flatten_grid(common[fit]).double()))
    train=normalized.reshape(len(common),*GRID,-1)[fit].reshape(len(fit)*GRID[0]*GRID[1],-1)
    values=dict(physical_aug=z["physical_nonlinear"],deep_change=z["deep_change"],
                deep_change_shift=z["deep_change"].roll((2,4),(-2,-1)))
    a={}
    for arm,v in values.items():
        state=fingerprint_features(v,train,fit,.03)
        a[arm]=innovations(v,normalized,state).reshape(len(v),*GRID,RANK).permute(0,3,1,2).contiguous().float()
    a["zero"]=torch.zeros_like(a["deep_change"])
    return a


def train(p,extra,fit,held,name):
    update_seed=42
    torch.manual_seed(update_seed)
    arch=Decoder().cuda()
    query,flow=context(p)
    opt=torch.optim.AdamW(arch.parameters(),lr=.0005,weight_decay=1e-4)
    deck=torch.Generator().manual_seed(update_seed)
    series=[]
    outputs={}
    for i in range(1,STEPS[-1]+1):
        idx=[fit[j] for j in torch.randperm(len(fit),generator=deck)[:8].tolist()]
        d,z=arch(query[idx],extra[idx],flow[idx])
        err=((p.base[idx]+d-p.target[idx])/SCALE).square()
        opt.zero_grad(set_to_none=True)
        err.mean().backward()
        grad=torch.nn.utils.clip_grad_norm_(arch.parameters(),1.)
        stem=arch.spatial.weight.grad.norm()
        if i==1:
            assert not torch.count_nonzero(d)
        if i==2:
            assert stem>0
        opt.step()
        series.append([float(x) for x in (i,err.mean(),err[:,:,:1].mean(),err[:,:,:5].mean(),err[:,:,-5:].mean(),
                                           grad,stem,z.var(),d.square().mean())])
        if i in STEPS:
            with torch.no_grad():
                pred=p.base[held]+arch(query[held],extra[held],flow[held])[0]
                assert pred.isfinite().all()
                outputs[i]=pred.cpu()
            torch.save(arch.state_dict(),OUT/f"{name}_{i}.pt")
    with (OUT/f"{name}_training.csv").open("w") as file:
        w=csv.writer(file)
        w.writerow(("update","loss","first","early5","late5","grad","stem_grad","state_variance","increment_energy"))
        w.writerows(series)
    return outputs


def score(raw):
    m=[]
    for (d,k,rate),u in pd.concat((raw,raw.assign(rate=0))).groupby(["modality","checkpoint","rate"]):
        for metric in METRICS:
            a=u.groupby(["group","file","arm"])[metric].mean().unstack()
            assert len(a)==16
            for arm in ARMS:
                for ref in ("frozen_base","zero","physical_aug","deep_change_shift","native","simple_refit","full"):
                    if arm!=ref:
                        m.append(dict(domain=d,checkpoint=k,rate=rate,metric=metric,arm=arm,reference=ref,**boot(a[[arm,ref]],gain)))
    t=pd.DataFrame(m)
    t.to_csv(OUT/"paired.csv",index=False)
    print(t.query("rate==0 and metric in ['mse','dynamic'] and arm=='deep_change'")[["domain","checkpoint","metric","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    archive,proof=panels()
    data=[]
    for domain,p in archive.items():
        values=load(domain)
        bank={k:values[k].cuda() for k in ("deep","skip","clean")}
        for fold,group in enumerate(FOLDS):
            fit,held=fold_arrays(p.rows,group)
            extras=condition_maps(p,bank,fit)
            f={a:train(p,extras[a],fit,held,f"{domain}_{fold}_{a}") for a in ARMS}
            actual=p.target[held].cpu()
            rows=[p.rows[j] for j in held]
            meta=SimpleNamespace(rows=rows,target=actual,mask=torch.ones_like(actual[:,0],dtype=torch.bool))
            for k in STEPS:
                pz={a:v[held] for a,v in p.refs.items() if a in ("frozen_base","native","simple_refit","strong_direct","full","empirical")}
                pz.update({a:f[a][k] for a in ARMS})
                result=physical_rows(meta,pz,42,k)
                data.extend(dict(row,modality=domain,fold=fold,boundary=rows[j//20%len(held)]["boundary"])
                            for j,row in enumerate(result))
            print(domain,fold,"scored",flush=True)
    t=pd.DataFrame(data)
    assert t.groupby(["modality","file","origin","rate","arm","checkpoint"]).lead.nunique().eq(20).all()
    t=t.assign(first=t.mse.where(t.lead.eq(1)),early5=t.mse.where(t.lead.le(5)),late5=t.mse.where(t.lead.ge(16)))
    t.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    score(t)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),protocol=sha_file(ROOT/"NONLINEAR.md"),capture=sha_file(ARCHIVE),
          products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"},targets=proof,rows=len(t),
          trainable_parameters=sum(p.numel() for p in Decoder().parameters()),seed=42,
          fits=len(FOLDS)*len(archive)*len(ARMS),steps=list(STEPS),new_denoises=0))


if __name__=="__main__":
    main()
