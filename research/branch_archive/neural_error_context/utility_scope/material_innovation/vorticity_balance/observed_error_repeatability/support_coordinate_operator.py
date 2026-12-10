"""Fit per-window signed residual coordinates in a learned shared velocity basis."""
import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file, write
from conditional_exposure import from_previous
from coverage_directions import ROOT_OUT, checked_model, coverage_splits
from episode_data import Support
from fit_excitation_coverage import STEPS
from fit_operator import predict
from fit_signed_state import inputs, readouts, schedule
from local_context_operator import CUTS
from probe_repeatability import PANEL_NAMES, ROOT, load_panels, select
from regime_data import SCALE
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_external import GZIP


OUT=ROOT/"operator"
ARMS=("signed","shifted","power","direct")


def pool(x):
    return F.avg_pool3d(x,(1,4,4))


def vector_channels(x, point, a, b, dt):
    last=x[:,:,-1:]
    clock=dt[:,None,None,None,None].expand_as(point[:,:1])
    motion=(last-x[:,:,-5:-4]).expand_as(point)/4
    features=torch.cat((point-last, a-point, b-point, point.diff(dim=2,prepend=last),motion),dim=1)
    return torch.cat(((pool(features)/SCALE).asinh(),pool(clock)),dim=1)


def cadence(p):
    return torch.as_tensor(p["rows"].rate.to_numpy(),device=p["x"].device,dtype=p["x"].dtype)


@torch.no_grad()
def observed(p,helper):
    s,e=[],[]
    for cut in CUTS:
        x=p["x"][:,:,:cut].contiguous()
        predictions=[helper.forecasts(a) for a in x.split(8)]
        point,others=(torch.cat(v) for v in zip(*predictions))
        target=p["x"][:,:,cut:cut+4]
        s.append(vector_channels(x,point,others[:,:,0],others[:,:,1],cadence(p)))
        e.append(pool(target-point)/SCALE)
    return torch.cat(s,dim=2),torch.cat(e,dim=2)


def build(p,a,history):
    q=vector_channels(p["x"],p["c"],a,p["h"],cadence(p))
    native=(pool(p["b"]-p["c"])/SCALE).asinh()
    lead=torch.arange(1,21,device=q.device,dtype=q.dtype).view(1,1,20,1,1).expand_as(q[:,:1])/20
    return (*history,q,torch.cat((q,native,lead),dim=1))


class SupportCoordinate(nn.Module):
    def __init__(self):
        super().__init__()
        self.axis=nn.Sequential(nn.Conv3d(11,8,(1,3,3),padding=(0,1,1)),nn.SiLU(),nn.Conv3d(8,4,1))
        self.base=nn.Sequential(nn.Conv3d(14,12,(3,1,1),padding=(1,0,0)),nn.SiLU())
        self.ridge=nn.Linear(2,2)
        self.update=nn.Conv3d(12,2,1)
        self.out=nn.Conv3d(16,2,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def axes(self,x):
        z=self.axis(x).tanh()
        n,_,t,h,w=z.shape
        return z.reshape(n,2,2,t,h,w).permute(0,4,5,3,1,2)

    def forward(self,s,err,q,raw,mode):
        o=self.axes(s)
        e=err.permute(0,3,4,2,1)
        if mode=="shifted":
            orig=e.shape
            e=e.reshape(*orig[:3],3,4,2).roll(2,dims=4).reshape(orig)
        elif mode=="power":
            e=e.abs()
        gram=torch.einsum("nhwtva,nhwtvb->nhwab",o,o)/o.shape[3]
        cross=torch.einsum("nhwtva,nhwtv->nhwa",o,e)/o.shape[3]
        base_var=gram.diagonal(dim1=-2,dim2=-1)
        reg=torch.diag_embed(F.softplus(self.ridge(base_var))*.1+.04)
        coeff=torch.linalg.solve(gram+reg,cross.unsqueeze(-1)).squeeze(-1)
        weights=coeff.permute(0,3,1,2).unsqueeze(2)
        if mode=="direct":
            weights=weights*0.
        axis=self.axes(q)
        context=self.base(raw)
        current=self.update(context).sigmoid()
        state=weights*current
        vx=torch.einsum("nhwtva,nathw->nvthw",axis,state)
        prec=base_var.permute(0,3,1,2).unsqueeze(2).expand_as(vx)
        learned=self.out(torch.cat((context,vx,prec),dim=1))
        return F.interpolate(learned,size=(20,32,64),mode="trilinear",align_corners=True)*SCALE,state


def train(data,p,draws,path,stamp,seed):
    path.mkdir(parents=True,exist_ok=True)
    state_path=path/"receipt.json"
    if state_path.exists():
        frozen=read_json(state_path)
        assert frozen["definition"]==stamp and read_json(path/"draws.json")==draws
        assert all(sha_file(path/k)==v for k,v in frozen["products"].items())
        return
    mode=path.name
    torch.manual_seed(seed)
    model=SupportCoordinate().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00035,weight_decay=.001)
    logs=[]
    for step,j in enumerate(draws,1):
        delta,z=model(*(x[j] for x in data),mode)
        guess=p["c"][j]+delta
        if step==1:
            assert torch.equal(guess,p["c"][j])
        e=((guess-p["y"][j])/SCALE).square()
        opt.zero_grad(set_to_none=True)
        e.mean().backward()
        grad=nn.utils.clip_grad_norm_(model.parameters(),.25)
        encoded=model.axis[0].weight.grad.norm()
        if step==2 and mode!="direct":
            assert encoded.item()>0
        opt.step()
        values=[e.mean(),e[:,:,0].mean(),e[:,:,:5].mean(),e[:,:,-5:].mean(),delta.square().mean(),z.var(unbiased=False),grad,encoded]
        logs.append([step,*torch.stack(values).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(model.state_dict(),path/f"step{step}.pt")
    p=pd.DataFrame(logs,columns=["step","mse","first","early5","late5","energy","state_variance","gradient","axis_grad"])
    assert np.isfinite(p.to_numpy()).all()
    p.to_csv(path/"train.csv",index=False)
    write(path/"draws.json",draws)
    write(state_path,dict(definition=stamp,updates=len(draws),parameters=sum(z.numel() for z in model.parameters()),
                          products={f.name:sha_file(f) for f in path.iterdir() if f!=state_path}))


def restore(path,step):
    f=path/f"step{step}.pt"
    assert sha_file(f)==read_json(path/"receipt.json")["products"][f.name]
    model=SupportCoordinate().cuda().eval()
    model.load_state_dict(torch.load(f,weights_only=True,map_location="cpu"))
    return model


def main(seed):
    panels,encoded,identity=load_panels()
    helper=Support()
    dest=OUT/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    lock=dest/"definition.json"
    stamp=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"OPERATOR_PROTOCOL.md"),data=identity,seed=seed,
               directions=sha_file(ROOT_OUT/str(seed)/"receipt.json"),arms=list(ARMS),steps=list(STEPS),cuts=list(CUTS))
    if lock.exists():
        assert read_json(lock)==stamp
    else:
        write(lock,stamp)
    fingerprint=sha_file(lock)
    receipts,raw={},[]
    for fold,held in enumerate(FOLDS):
        source,forecasts=from_previous(coverage_splits(panels,encoded,held),fold,seed)
        data=build(source,forecasts[0],observed(source,helper))
        draws=schedule(source,list(range(len(source["rows"]))),seed+fold)
        direct=checked_model(seed,fold,"broad")
        cases=[]
        for scope,p,enc in zip(PANEL_NAMES,panels,encoded):
            _,j=fold_arrays(p["rows"].to_dict("records"),held)
            test=select(p,j)
            assert not set(source["rows"].actual_file)&set(test["rows"].file)
            a=predict(direct,enc,j,"solve_blank").cuda()
            v=build(test,a,observed(test,helper))
            meta=inputs(p,j)
            cases.append((scope,v,test["c"],meta))
            for name,y in p["refs"].items():
                raw.extend(dict(z,scope=scope) for z in readouts(meta,y[j],name,0,seed,"numerical",fold))
            raw.extend(dict(z,scope=scope) for z in readouts(meta,a,"frozen_broad_field",0,seed,"numerical",fold))
        for mode in ARMS:
            dir_=dest/str(fold)/mode
            train(data,source,draws,dir_,fingerprint,seed)
            receipts[f"{fold}/{mode}"]=sha_file(dir_/"receipt.json")
            for step in STEPS:
                model=restore(dir_,step)
                for scope,v,base,meta in cases:
                    with torch.inference_mode():
                        d=torch.cat([model(*x,mode)[0] for x in zip(*(a.split(8) for a in v))])
                    raw.extend(dict(z,scope=scope) for z in readouts(meta,base+d,mode,step,seed,"numerical",fold))
            print(f"{seed} fold {fold} {mode}: trained and issued",flush=True)
    p=pd.DataFrame(raw)
    k=["scope","file","boundary","rate","arm","checkpoint"]
    assert not p.duplicated(k+["lead"]).any() and p.groupby(k).lead.nunique().eq(20).all()
    p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16))
             ).to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
    write(dest/"receipt.json",dict(definition=fingerprint,fits=receipts,updates=len(receipts)*STEPS[-1],
                                   new_native_denoises=0,new_confirmation_opened=0,
                                   products={f.name:sha_file(f) for f in dest.iterdir() if f.is_file() and f.name!="receipt.json"}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    main(parser.parse_args().seed)
