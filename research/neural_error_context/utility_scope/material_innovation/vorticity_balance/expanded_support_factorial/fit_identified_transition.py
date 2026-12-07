"""Learn a spatial dynamics operator via observed-only local identification."""
import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire import CACHE
from acquire_poitiers import sha_file,write
from fit_expanded_anchor import OUT as ANCHOR,fit_reader
from fit_excitation_coverage import STEPS
from fit_larger_sources import OUT as LARGER,older
from fit_operator import predict as forecast_direct
from fit_signed_state import inputs,readouts,schedule
from local_context_operator import SCALE
from probe_repeatability import PANEL_NAMES,load_panels
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from train_expanded_controls import ROOT,fold_bundle


OUT=ROOT/"identified_transition"
ARMS=("recurrent","parallel","misaligned","unsigned","blank")
STATE=4
DRIVE=3
REGULARIZATION=.12


def tile(x):
    return x.permute(0,3,4,2,1).contiguous()


def channel(x):
    return x.permute(0,4,3,1,2).contiguous()


def pairs(x,sequent):
    before=tile(x).unflatten(3,(3,4))
    return (before[...,1:,:] if sequent else before[...,:-1,:]).flatten(3,4)


def identified(error,driver,shift):
    q=pairs(error,False)
    f=pairs(driver,False)
    y=tile(error).unflatten(3,(3,4))[...,1:,:]
    if shift:
        y=y.roll(1,dims=3)
    y=y.flatten(3,4)
    x=torch.cat((q,f),dim=-1)
    xt=x.transpose(-1,-2)
    gram=(xt@x)/x.shape[-2]
    eye=torch.eye(STATE+DRIVE,device=x.device,dtype=x.dtype)
    congruent=(xt@y)/x.shape[-2]
    result=torch.linalg.solve(gram+REGULARIZATION*eye,congruent)
    recurrent,forced=result.split((STATE,DRIVE),dim=-2)
    norm=recurrent.square().sum((-1,-2),keepdim=True).add(1e-12).sqrt()
    return recurrent/(norm/.9).clamp_min(1),forced


class IdentifiedState(nn.Module):
    def __init__(self):
        super().__init__()
        self.error=nn.Conv3d(2,STATE,1)
        self.drive=nn.Conv3d(8,DRIVE,1)
        self.native=nn.Conv3d(2,DRIVE,1,bias=False)
        self.query=nn.Sequential(nn.Conv3d(12,12,3,padding=1),nn.SiLU())
        self.output=nn.Sequential(nn.Conv3d(24+STATE,14,3,padding=1),nn.SiLU(),nn.Conv3d(14,2,1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self,obs,e,q,d,mode):
        if mode=="unsigned":
            e=e.abs()
        observed=self.error(e).tanh()
        history=self.drive(obs).tanh()
        recent=tile(observed)[:,:,:,-1:]
        incoming=tile((self.drive(q)+self.native(d[:,8:10])).tanh())
        recurrence,input_map=identified(observed,history,mode=="misaligned")
        driven=incoming@input_map
        if mode=="parallel":
            z=(recent@recurrence+driven).tanh()
        elif mode=="blank":
            z=driven*0.
        else:
            frames=[]
            stage=recent
            for step in driven.split(1,dim=3):
                stage=(stage@recurrence+step).tanh()
                frames.append(stage)
            z=torch.cat(frames,dim=3)
        stem=self.query(d)
        whole=stem.mean(dim=2,keepdim=True).expand_as(stem)
        raw=self.output(torch.cat((stem,whole,channel(z)),dim=1))
        field=F.interpolate(raw,size=(20,32,64),mode="trilinear",align_corners=True)*SCALE
        return field,z,recurrence


def train(source,anchor,arm,loc,draws,stamp,seed):
    loc.mkdir(parents=True,exist_ok=True)
    note=loc/"receipt.json"
    if note.is_file():
        prior=read_json(note)
        assert prior["definition"]==stamp and read_json(loc/"draws.json")==draws
        assert all(sha_file(loc/k)==v for k,v in prior["products"].items())
        return
    torch.manual_seed(seed)
    model=IdentifiedState().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00045,weight_decay=.001)
    hist=[]
    for step,ii in enumerate(draws,1):
        signal,state,mat=model(*(u[ii] for u in source["features"]),arm)
        now=anchor[ii]+signal
        if step==1:
            assert torch.equal(now,anchor[ii])
        loss=((now-source["y"][ii])/SCALE).square()
        opt.zero_grad(set_to_none=True)
        loss.mean().backward()
        grad=nn.utils.clip_grad_norm_(model.parameters(),.5)
        err=model.error.weight.grad.norm()
        if step==2:
            assert (err.item()>0.) if arm!="blank" else (err.item()==0.)
        opt.step()
        hist.append([step,*torch.stack((loss.mean(),loss[:,:,0].mean(),loss[:,:,:5].mean(),loss[:,:,-5:].mean(),
                                       signal.square().mean(),state.var(unbiased=False),grad,err,mat.square().sum((-1,-2)).mean())).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(model.state_dict(),loc/f"step{step}.pt")
    tab=pd.DataFrame(hist,columns=["step","mse","first","early5","late5","energy","state_var","grad","error_grad","map_energy"])
    assert np.isfinite(tab.to_numpy()).all()
    tab.to_csv(loc/"train.csv",index=False)
    write(loc/"draws.json",draws)
    write(note,dict(definition=stamp,updates=len(hist),parameters=sum(p.numel() for p in model.parameters()),
                    products={f.name:sha_file(f) for f in loc.iterdir() if f!=note}))


def restore(loc,step):
    f=loc/f"step{step}.pt"
    assert sha_file(f)==read_json(loc/"receipt.json")["products"][f.name]
    net=IdentifiedState().cuda().eval()
    net.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    return net


@torch.inference_mode()
def predict(model,q,arm):
    return torch.cat([model(*u,arm)[0] for u in zip(*(f.split(8) for f in q))])


def run(seed):
    panels,encoded,identity=load_panels()
    extra,more=older()
    dest=OUT/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    prior=ANCHOR/str(seed)
    built=read_json(prior/"receipt.json")
    cache=CACHE/built["oof_cache"]
    assert sha_file(cache)==built["oof_sha256"]
    states=torch.load(cache,map_location="cpu",weights_only=False)["folds"]
    earlier=LARGER/str(seed)
    note=dest/"definition.json"
    cfg=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"IDENTIFIED_TRANSITION_PROTOCOL.md"),
             data=identity,extra=more,source_anchor=sha_file(prior/"receipt.json"),outer_anchor=sha_file(earlier/"receipt.json"),
             seed=seed,arms=list(ARMS),steps=list(STEPS),reg=REGULARIZATION)
    if note.is_file():
        assert read_json(note)==cfg
    else:
        write(note,cfg)
    rows,weights=[],{}
    for fold,held in enumerate(FOLDS):
        source=fold_bundle(panels,encoded,extra,held)
        given=states[fold]
        for r,s in zip(source["rows"].itertuples(index=False),given["index"]):
            assert (r.file,int(r.boundary),int(r.rate),int(r.group))==(s["file"],int(s["boundary"]),int(s["rate"]),int(s["group"]))
        assert len(given["anchor"])==len(source["rows"])
        base=given["anchor"].cuda()
        draws=schedule(source,list(range(len(source["rows"]))),seed+fold)
        direct=fit_reader(earlier,fold)
        evals=[]
        for scope,p,q in zip(PANEL_NAMES,panels,encoded):
            _,j=fold_arrays(p["rows"].to_dict("records"),held)
            assert not set(source["rows"].file)&set(p["rows"].iloc[j].file)
            a=forecast_direct(direct,q,j,"solve_blank").cuda()
            evals.append((scope,inputs(p,j),tuple(f[j] for f in q["features"]),a))
        for arm in ARMS:
            loc=dest/str(fold)/arm
            train(source,base,arm,loc,draws,sha_file(note),seed)
            weights[f"{fold}/{arm}"]=sha_file(loc/"receipt.json")
            for step in STEPS:
                model=restore(loc,step)
                for scope,meta,q,a in evals:
                    field=a+predict(model,q,arm)
                    rows.extend(dict(z,scope=scope) for z in readouts(meta,field,arm,step,seed,"numerical",fold))
            print(seed,fold,arm,"complete",flush=True)
    p=pd.DataFrame(rows)
    p=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16)))
    p=pd.concat((p,checked(prior,"physical_leads.csv.gz")),ignore_index=True)
    k=["scope","file","boundary","rate","arm","checkpoint"]
    assert not p.duplicated(k+["lead"]).any() and p.groupby(k).lead.nunique().eq(20).all()
    p.to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
    write(dest/"receipt.json",dict(definition=sha_file(note),fits=weights,updates=len(weights)*STEPS[-1],
                                   new_native_denoises=0,new_confirmation_opened=0,
                                   products={f.name:sha_file(f) for f in dest.iterdir() if f.is_file() and f.name!="receipt.json"}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    run(parser.parse_args().seed)
