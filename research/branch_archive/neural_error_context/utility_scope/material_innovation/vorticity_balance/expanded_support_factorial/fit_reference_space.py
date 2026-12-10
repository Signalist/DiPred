"""Learn an out-of-span physical residual in addition to matched two-direction calibration."""
import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire import CACHE
from acquire_poitiers import sha_file,write
from fit_expanded_anchor import OUT as ANCHOR,anchor_dirs,fit_reader,wrapper_history
from fit_excitation_coverage import STEPS
from fit_larger_sources import OUT as LARGER,older
from fit_operator import predict as base_predict
from fit_signed_state import inputs,readouts,schedule
from local_context_operator import SCALE,pool
from probe_repeatability import PANEL_NAMES,load_panels
from regime_data import moments,spread,tiled
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from train_expanded_controls import ROOT,fold_bundle


OUT=ROOT/"reference_space"
ARMS=("full_signed","full_unsigned","full_shift","full_blank","in_plane")


def prepared(bundle,anchor,history):
    a,err,_,features=bundle["features"]
    v=bundle["c"]
    d,s=anchor_dirs(v,anchor,history)
    amp_d=moments(d,d).sqrt()
    amp_s=moments(s,s).sqrt()
    a1=[(pool(v)/SCALE).asinh() for v in (d,history-v)]
    a2=[(pool(spread(v))/SCALE).asinh() for v in (amp_d,amp_s)]
    x=torch.cat((features,*a1,*a2),dim=1)
    rate=torch.as_tensor(bundle["rows"].rate.to_numpy(),device=v.device,dtype=torch.long)
    return a,err,x,d,s,amp_d,rate


def project(field,d,s):
    result=0.
    for basis in (d,s):
        power=moments(basis,basis)
        result=result+basis*spread(moments(basis,field)/power.clamp_min(1e-12))
    return result


class ReferenceSpace(nn.Module):
    def __init__(self):
        super().__init__()
        self.support=nn.Sequential(nn.Conv3d(10,6,(3,1,1),padding=(1,0,0)),nn.SiLU(),nn.Conv3d(6,6,1))
        self.direct=nn.Sequential(nn.Conv3d(18,8,1),nn.SiLU(),nn.Conv3d(8,8,3,padding=1,groups=8),nn.SiLU())
        self.local=nn.Sequential(nn.Conv3d(14,8,(3,1,1),padding=(1,0,0)),nn.SiLU(),nn.Conv3d(8,4,1))
        self.ordinary=nn.Parameter(torch.zeros(2,2))
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)

    def forward(self,a,e,x,d,s,mag,r,mode):
        if mode=="full_unsigned":
            e=e.abs()
        elif mode=="full_shift":
            e=e.roll(4,dims=2)
        elif mode=="full_blank":
            e=e*0.
        support=self.support(torch.cat((a,e),dim=1)).mean(dim=2,keepdim=True)
        q=self.direct(x)
        state=support.expand(-1,-1,q.shape[2],-1,-1)
        f=self.local(torch.cat((q,state),dim=1))
        f=F.interpolate(f,size=(20,32,64),mode="trilinear",align_corners=True)
        about=self.ordinary[r-1].view(-1,2,1,1,1)
        amplitudes=about+tiled(f[:,:2]).tanh()
        in_plane=d*spread(amplitudes[:,:1])+s*spread(amplitudes[:,1:])
        raw=f[:,2:].tanh()*spread(mag)
        part=project(raw,d,s)
        shape=part if mode=="in_plane" else raw-part
        return in_plane+shape,support,shape


def train(fields,a,y,kind,loc,draws,stamp,seed):
    loc.mkdir(parents=True,exist_ok=True)
    note=loc/"receipt.json"
    if note.is_file():
        previous=read_json(note)
        assert previous["definition"]==stamp and read_json(loc/"draws.json")==draws
        assert all(sha_file(loc/k)==v for k,v in previous["products"].items())
        return
    torch.manual_seed(seed)
    model=ReferenceSpace().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    traces=[]
    for step,j in enumerate(draws,1):
        delta,context,shape=model(*(x[j] for x in fields),kind)
        issue=a[j]+delta
        if step==1:
            assert torch.equal(issue,a[j])
        loss=((issue-y[j])/SCALE).square()
        opt.zero_grad(set_to_none=True)
        loss.mean().backward()
        grad=nn.utils.clip_grad_norm_(model.parameters(),.4)
        ctx=model.support[0].weight.grad.norm()
        if step==2:
            assert ctx.item()>0.
        if kind!="in_plane" and step in (2,160,480):
            assert max(moments(shape,u[j]).abs().max().item() for u in fields[3:5])<2e-6
        opt.step()
        z=(loss.mean(),loss[:,:,0].mean(),loss[:,:,:5].mean(),loss[:,:,-5:].mean(),delta.square().mean(),
           shape.square().mean(),context.var(unbiased=False),grad,ctx,*model.ordinary.detach().flatten())
        traces.append([step,*torch.stack(z).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(model.state_dict(),loc/f"step{step}.pt")
    p=pd.DataFrame(traces,columns=["step","mse","first","early5","late5","energy","shape_energy","state_var","grad","state_grad",
                                   "offset_1a","offset_1h","offset_2a","offset_2h"])
    assert np.isfinite(p.to_numpy()).all()
    p.to_csv(loc/"train.csv",index=False)
    write(loc/"draws.json",draws)
    write(note,dict(definition=stamp,updates=len(traces),parameters=sum(p.numel() for p in model.parameters()),
                    products={f.name:sha_file(f) for f in loc.iterdir() if f!=note}))


def restore(loc,step):
    f=loc/f"step{step}.pt"
    assert sha_file(f)==read_json(loc/"receipt.json")["products"][f.name]
    model=ReferenceSpace().cuda().eval()
    model.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    return model


@torch.inference_mode()
def predict(model,design,mode):
    a=[]
    for streams in zip(*(x.split(8) for x in design)):
        d,_,shape=model(*streams,mode)
        a.append((d,shape.square().mean((1,2,3,4))))
    return tuple(torch.cat(q) for q in zip(*a))


def run(seed):
    p,encoded,data=load_panels()
    addition,new=older()
    ref=ANCHOR/str(seed)
    old=LARGER/str(seed)
    proof=read_json(ref/"receipt.json")
    cache=CACHE/proof["oof_cache"]
    assert sha_file(cache)==proof["oof_sha256"]
    oof=torch.load(cache,map_location="cpu",weights_only=False)["folds"]
    dest=OUT/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    lock=dest/"definition.json"
    stamp=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"REFERENCE_SPACE_PROTOCOL.md"),identity=data,extra=new,
               anchor=sha_file(ref/"receipt.json"),seed=seed,arms=list(ARMS),steps=list(STEPS))
    if lock.is_file():
        assert read_json(lock)==stamp
    else:
        write(lock,stamp)
    fits,readings,energies={},[],[]
    for fold,held in enumerate(FOLDS):
        source=fold_bundle(p,encoded,addition,held)
        identity=oof[fold]
        for a,b in zip(source["rows"].itertuples(),identity["index"]):
            assert (a.file,int(a.boundary),int(a.rate),int(a.group))==(b["file"],int(b["boundary"]),int(b["rate"]),int(b["group"]))
        cross=identity["anchor"].cuda()
        assert len(cross)==len(source["rows"])
        history=wrapper_history(p,addition,source)
        train_input=prepared(source,cross,history)
        draws=schedule(source,list(range(len(source["rows"]))),seed+fold)
        model_a=fit_reader(old,fold)
        evals=[]
        for scope,panel,q in zip(PANEL_NAMES,p,encoded):
            _,j=fold_arrays(panel["rows"].to_dict("records"),held)
            assert not set(source["rows"].file)&set(panel["rows"].iloc[j].file)
            target=dict(c=panel["c"][j],rows=panel["rows"].iloc[j],features=tuple(v[j] for v in q["features"]))
            a=base_predict(model_a,q,j,"solve_blank").cuda()
            design=prepared(target,a,panel["h"][j])
            evals.append((scope,inputs(panel,j),design,a,panel["rows"].iloc[j]))
        for arm in ARMS:
            loc=dest/str(fold)/arm
            train(train_input,cross,source["y"],arm,loc,draws,sha_file(lock),seed)
            fits[f"{fold}/{arm}"]=sha_file(loc/"receipt.json")
            for step in STEPS:
                model=restore(loc,step)
                for scope,meta,design,a,roster in evals:
                    d,energy=predict(model,design,arm)
                    readings.extend(dict(z,scope=scope) for z in readouts(meta,a+d,arm,step,seed,"numerical",fold))
                    rows=roster[["file","group","rate","boundary"]].copy()
                    energies.append(rows.assign(scope=scope,fold=fold,step=step,arm=arm,extra_energy=energy.cpu().numpy(),
                                                correction_energy=d.square().mean((1,2,3,4)).cpu().numpy()))
            print(seed,fold,arm,"complete",flush=True)
    p=pd.DataFrame(readings)
    p=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16)))
    p=pd.concat((p,checked(ref,"physical_leads.csv.gz")),ignore_index=True)
    k=["scope","file","boundary","rate","arm","checkpoint"]
    assert not p.duplicated(k+["lead"]).any() and p.groupby(k).lead.nunique().eq(20).all()
    p.to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(energies,ignore_index=True).to_csv(dest/"energy.csv",index=False)
    write(dest/"receipt.json",dict(definition=sha_file(lock),fits=fits,updates=len(fits)*STEPS[-1],new_native_denoises=0,
                                   new_confirmation_opened=0,
                                   products={x.name:sha_file(x) for x in dest.iterdir() if x.is_file() and x.name!="receipt.json"}))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    run(cli.parse_args().seed)
