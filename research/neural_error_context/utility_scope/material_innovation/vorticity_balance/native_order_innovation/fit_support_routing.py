"""Adapt arbitrary learned velocity corrections using their verified effects inside the observation."""
import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file,write
from coverage_directions import ROOT_OUT as DIRECTION,coverage_splits
from episode_data import Support
from fit_excitation_coverage import STEPS,extended,pick
from fit_native_order import ROOT
from fit_signed_state import inputs,readouts,schedule
from local_context_operator import CUTS,SCALE,local_features,pool
from native_contribution import OUT as NATIVE,positions
from probe_repeatability import PANEL_NAMES,load_panels
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_components import checked
from score_external import GZIP


OUT=ROOT/"support_routing"
ARMS=("adaptive_signed","source_only","adaptive_shift","adaptive_power")
EXPERTS=3


@torch.no_grad()
def support_views(history,rate,helper):
    out=[]
    measured=[]
    lead=torch.arange(1,5,device=history.device,dtype=history.dtype)[None,None,:,None,None]/20
    for cut in CUTS:
        past=history[:,:,:cut].contiguous()
        issued=[helper.forecasts(x) for x in past.split(8)]
        point,alternative=(torch.cat(u) for u in zip(*issued))
        incoming=local_features(past,point,alternative[:,:,0])
        variation=(pool(alternative[:,:,1]-alternative[:,:,0])/SCALE).asinh()
        timing=lead.expand_as(incoming[:,:1])
        dt=rate.to(history).view(-1,1,1,1,1).expand_as(timing)
        out.append(torch.cat((incoming,variation,dt,timing),dim=1))
        measured.append(pool(history[:,:,cut:cut+4]-point)/SCALE)
    return torch.cat(out,dim=2),torch.cat(measured,dim=2)


class LearnedCorrections(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv3d(12,14,3,padding=1),nn.SiLU())
        self.experts=nn.ModuleList(nn.Sequential(nn.Conv3d(14,8,3,padding=1),nn.SiLU(),nn.Conv3d(8,2,1))
                                   for _ in range(EXPERTS))
        self.source=nn.Conv3d(14,EXPERTS+1,1)
        for branch in self.experts:
            nn.init.zeros_(branch[-1].weight)
            nn.init.zeros_(branch[-1].bias)

    def predict_experts(self,f):
        return torch.stack([branch(f) for branch in self.experts],dim=1)

    def forward(self,query,support,observed,mode):
        q=self.stem(query)
        members=self.predict_experts(q)
        source=self.source(q)
        scale=(.5+source[:,-1:].sigmoid())
        logits=source[:,:EXPERTS]*scale
        with torch.no_grad():
            pilot=self.predict_experts(self.stem(support))
            if mode=="adaptive_shift":
                residual=observed.unflatten(2,(3,4)).roll(2,dims=3).flatten(2,3)
            else:
                residual=observed
            if mode=="adaptive_power":
                residual,pilot=residual.abs(),pilot.abs()
            actual=residual[:,None]
            gain=(2*actual*pilot-pilot.square()).mean(dim=(2,3))
            power=observed.square().mean(dim=(1,2))[:,None]+.06
            score=(gain/power).tanh().unsqueeze(2)
        if mode!="source_only":
            logits=logits+scale*score
        post=logits.softmax(dim=1)
        field=(post.unsqueeze(2)*members).sum(dim=1)
        forecast=F.interpolate(field,size=(20,32,64),mode="trilinear",align_corners=True)*SCALE
        return forecast,post,score


def prepare(p,encoded,helper):
    x=p["x"]
    rate=torch.as_tensor(p["rows"].rate.to_numpy(),device=x.device)
    return encoded["features"][-1],*support_views(x,rate,helper)


def train(source,mode,folder,draws,stamp,seed):
    folder.mkdir(parents=True,exist_ok=True)
    note=folder/"receipt.json"
    if note.is_file():
        prior=read_json(note)
        assert prior["definition"]==stamp and read_json(folder/"draws.json")==draws
        assert all(sha_file(folder/k)==v for k,v in prior["products"].items())
        return
    torch.manual_seed(seed)
    model=LearnedCorrections().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.001)
    logs=[]
    for step,j in enumerate(draws,1):
        d,w,likelihood=model(*(u[j] for u in source["streams"]),mode)
        base=source["c"][j]
        pred=base+d
        if step==1:
            assert torch.equal(pred,base)
        loss=((pred-source["y"][j])/SCALE).square()
        opt.zero_grad(set_to_none=True)
        loss.mean().backward()
        g=nn.utils.clip_grad_norm_(model.parameters(),.25)
        expert_grad=model.experts[0][0].weight.grad.norm()
        gate_grad=model.source.weight.grad.norm()
        if step==2:
            assert min(expert_grad.item(),gate_grad.item())>0.
        opt.step()
        h=-(w*w.clamp_min(1e-10).log()).sum(1).mean()
        vals=(loss.mean(),loss[:,:,0].mean(),loss[:,:,:5].mean(),loss[:,:,-5:].mean(),d.square().mean(),g,expert_grad,
              gate_grad,h,likelihood.mean(),likelihood.var(unbiased=False))
        logs.append([step,*torch.stack(vals).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(model.state_dict(),folder/f"step{step}.pt")
    p=pd.DataFrame(logs,columns=["step","mse","first","early5","late5","energy","gradient","expert_grad","gate_grad",
                                 "gate_entropy","short_gain","short_gain_variance"])
    assert np.isfinite(p.to_numpy()).all()
    p.to_csv(folder/"train.csv",index=False)
    write(folder/"draws.json",draws)
    write(note,dict(definition=stamp,updates=len(logs),parameters=sum(x.numel() for x in model.parameters()),
                    products={f.name:sha_file(f) for f in folder.iterdir() if f!=note}))


def reader(folder,step):
    f=folder/f"step{step}.pt"
    assert sha_file(f)==read_json(folder/"receipt.json")["products"][f.name]
    model=LearnedCorrections().cuda().eval()
    model.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    return model


@torch.inference_mode()
def predict(model,stream,mode):
    out=[model(*u,mode) for u in zip(*(v.split(8) for v in stream))]
    return tuple(torch.cat(v) for v in zip(*out))


def main(seed):
    panels,encoded,identity=load_panels()
    prior=NATIVE/str(seed)
    secondary=DIRECTION/str(seed)
    dest=OUT/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    note=dest/"definition.json"
    cfg=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"SUPPORT_ROUTING_PROTOCOL.md"),data=identity,seed=seed,
             native=sha_file(prior/"receipt.json"),secondary=sha_file(secondary/"receipt.json"),
             steps=list(STEPS),arms=list(ARMS),cuts=list(CUTS),experts=EXPERTS)
    if note.is_file():
        assert read_json(note)==cfg
    else:
        write(note,cfg)
    stamp=sha_file(note)
    helper=Support()
    views=tuple(prepare(p,q,helper) for p,q in zip(panels,encoded))
    raw=extended(dict(encoded[1],streams=views[1]),dict(encoded[2],streams=views[2]),("c","y"),("streams",))
    records,confidence,fits=[],[],{}
    for fold,held in enumerate(FOLDS):
        _,(train_p,_)=coverage_splits(panels,encoded,held)
        table=train_p["rows"]
        draws=schedule(train_p,list(range(len(table))),seed+fold)
        train_set=pick(raw,positions(raw,table),table,("c","y"),("streams",))
        active=[]
        for scope,p,v in zip(PANEL_NAMES,panels,views):
            _,j=fold_arrays(p["rows"].to_dict("records"),held)
            assert not set(table.actual_file)&set(p["rows"].iloc[j].file)
            active.append((scope,inputs(p,j),p["c"][j],tuple(z[j] for z in v),p["rows"].iloc[j]))
        for mode in ARMS:
            folder=dest/str(fold)/mode
            train(train_set,mode,folder,draws,stamp,seed)
            fits[f"{fold}/{mode}"]=sha_file(folder/"receipt.json")
            for step in STEPS:
                model=reader(folder,step)
                for scope,meta,center,data,tab in active:
                    d,w,likelihood=predict(model,data,mode)
                    records.extend(dict(z,scope=scope) for z in readouts(meta,center+d,mode,step,seed,"numerical",fold))
                    summary=tab[["file","group","rate","boundary"]].copy()
                    for i in range(EXPERTS):
                        summary[f"weight_{i}"]=w[:,i].mean((1,2,3)).cpu().numpy()
                        summary[f"gain_{i}"]=likelihood[:,i].mean((1,2,3)).cpu().numpy()
                    confidence.append(summary.assign(arm=mode,checkpoint=step,fold=fold,seed=seed,scope=scope))
            print(seed,fold,mode,"complete",flush=True)
    p=pd.DataFrame(records)
    p=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16)))
    refs=checked(secondary,"physical_leads.csv.gz")
    p=pd.concat((p,checked(prior,"physical_leads.csv.gz"),refs[refs.arm.isin(("source_base","source_history"))].assign(checkpoint=0)),
                ignore_index=True)
    k=["scope","file","boundary","rate","arm","checkpoint"]
    assert p.groupby(k).lead.nunique().eq(20).all() and not p.duplicated(k+["lead"]).any()
    p.to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(confidence,ignore_index=True).to_csv(dest/"gates.csv",index=False)
    write(dest/"receipt.json",dict(definition=stamp,fits=fits,updates=len(fits)*STEPS[-1],
                                   new_native_denoises=0,new_confirmation_opened=0,
                                   products={f.name:sha_file(f) for f in dest.iterdir() if f.is_file() and f.name!="receipt.json"}))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    main(cli.parse_args().seed)
