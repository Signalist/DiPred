"""Learn a latent perturbation from real observed support while preserving the native point."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from analyze_alignment import paired, render
from episode_data import Support
from fit_frozen import HERE, META_FIELDS, scales
from fit_modal import schedule
from flow import configure
from frozen_inputs import DATA_FIELDS, HISTORY, load_activity, load_registered
from history_basis import XOnlyCenter
from kinematics_data import device, digest
from perturbation_smoke import center, differentiable_tangent
from physical_metrics import rows
from projected_phase import short_issues, slices
from readout_data import FIT, VALID
from score_calibrator import METRICS
from signed_transition import offsets
from state_data import CHECKPOINT, Native


OUT=HERE/"perturbation"
ANCHOR="simple_refit"
ARMS=("learned_tangent","wrong_time_tangent","matched_direct","no_native_direct")


def make_inputs(x,error,corrupt):
    last=x[:,:,-1:]
    scale=(x[:,:,-8:].diff(dim=2)).square().mean((1,2,3,4)).sqrt().clamp_min(2e-5)
    norm=scale[:,None,None,None]
    e=error
    if corrupt:
        shift=offsets(x,3)
        order=(shift.unsqueeze(-1)+torch.arange(4,device=x.device))%4
        index=(order+4*torch.arange(3,device=x.device)[None,:,None]).flatten(1)
        moved=error.gather(2,index[:,None,:,None,None].expand_as(error))
        e=moved
    features=torch.cat(((x-last).flatten(1,2),e.flatten(1,2),last.squeeze(2)),dim=1)
    return (features/norm).asinh(),scale


class Proposal(nn.Module):
    def __init__(self,width=24):
        super().__init__()
        self.first=nn.Conv2d(66,width,3,padding=1)
        self.enc=nn.Conv2d(width,width,4,stride=2,padding=1)
        self.local=nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.GroupNorm(6,width),nn.SiLU(),
                                 nn.Conv2d(width,width,3,padding=1),nn.SiLU())
        self.merge=nn.Conv2d(2*width,width,3,padding=1)
        self.out=nn.Conv2d(width,40,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,x):
        high=F.silu(self.first(x))
        low=F.silu(self.enc(high))
        low=F.interpolate(low+self.local(low),size=high.shape[-2:],mode="bilinear",align_corners=False)
        return self.out(F.silu(self.merge(torch.cat((high,low),dim=1)))).reshape(len(x),2,20,32,64).tanh()


@torch.no_grad()
def pack(data,helper):
    v=torch.cat([short_issues(x,helper) for x in data["x"].split(20)])
    return dict(x=data["x"],y=data["y"],b=data["native"],s=data[ANCHOR],h=data[HISTORY],e=v)


def prepare_draws(ia,ib,steps,seed):
    rng=np.random.default_rng(seed+6201)
    original=schedule(ia,ib,steps,seed)
    return [(rng.choice(i,size=4,replace=False),j[np.array([rng.integers(2),2+rng.integers(2)])])
            for i,j in original]


def phys(arm,net,x,error,native=None):
    z,scale=make_inputs(x,error,arm=="wrong_time_tangent")
    raw=net(z)
    if arm in ("learned_tangent","wrong_time_tangent"):
        norm=(x-native.mean)/native.std
        original,delta=differentiable_tangent(native,norm,4*raw)
        return center(delta),original
    return center(2.5*raw*scale[:,None,None,None,None]),None


def anchor(arm):
    return "h" if arm=="no_native_direct" else "s"


def fit_one(arm,train,index,draws,scale,device_net,seed,dst):
    torch.manual_seed(seed)
    net=Proposal().cuda()
    a,b=train
    ia,ib=index
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0005)
    units=(torch.tensor([scale[k] for k in ia.domain],device="cuda",dtype=torch.float32),
           torch.tensor([scale[k] for k in ib.domain],device="cuda",dtype=torch.float32))
    trace=[]
    primal_max=0.
    tangent="tangent" in arm
    calls=0
    stages=[]
    hook=None
    if tangent:
        hook=device_net.net.net.register_forward_pre_hook(lambda _net,inp:stages.append(int(inp[1][0])))
    try:
        for t,(i,j) in enumerate(draws):
            vals=(torch.cat((a[k][i],b[k][j])) for k in ("x","e",anchor(arm),"b","y"))
            x,e,c,q,y=vals
            u=torch.cat((units[0][i],units[1][j]))
            stages.clear()
            delta,primal=phys(arm,net,x,e,device_net)
            if tangent:
                assert stages==[99,66,33,0]
                calls+=4*len(x)
                primal_max=max(primal_max,float((primal-q).abs().max()))
                assert primal_max<.0015
            lead=(c+delta-y).square().mean((1,3,4))
            loss=(lead.mean(1)/u).mean()
            if t==0:
                assert torch.equal(c+delta,c)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step()
            trace.append(dict(update=t+1,loss=float(loss.detach()),physical_mse=float(lead.detach().mean()),
                              first=float(lead[:,0].detach().mean()),early5=float(lead[:,:5].detach().mean()),
                              late5=float(lead[:,-5:].detach().mean()),gradient=float(grad),
                              hidden_gradient=float(net.first.weight.grad.norm()),increment=float(delta.detach().square().mean()),
                              signed_alignment=float((delta.detach()*(y-c)).mean())))
            if (t+1)%75==0:
                print(arm,t+1,trace[-1]["physical_mse"],flush=True)
    finally:
        if hook:
            hook.remove()
    assert not tangent or all(p.grad is None for p in device_net.net.parameters())
    t=pd.DataFrame(trace)
    assert t.increment.iloc[0]==0 and t.hidden_gradient.iloc[1:6].max()>0 and np.isfinite(t.to_numpy()).all()
    t.to_csv(dst/f"{arm}_training.csv",index=False)
    p=dst/f"{arm}.pt"
    torch.save(net.state_dict(),p)
    r=dict(weights=digest(p),parameters=sum(v.numel() for v in net.parameters()),seed=seed,updates=len(draws),
           native_training_evaluations=calls,maximum_frozen_primal_drift=primal_max)
    return net.eval(),r


@torch.no_grad()
def evaluate(pool,index,models,native,helper):
    data=pack(pool,helper)
    raw=[]
    calls=0
    for s in slices(len(index),batch=10):
        x,e,y=(data[k][s] for k in ("x","e","y"))
        fixed=data["s"][s]
        tags=[dict(a,anchor=ANCHOR) for a in index.iloc[s].to_dict("records")]
        for ref in (*DATA_FIELDS,HISTORY):
            raw.extend(rows(tags,ref,pool[ref][s],y,fixed))
        for k,(net,_) in models.items():
            v,b=phys(k,net,x,e,native)
            if b is not None:
                assert (b-data["b"][s]).abs().max()<.0015
                calls+=4*len(x)
            actual=data[anchor(k)][s]+v
            assert torch.isfinite(actual).all() and v.mean(2).abs().max()<2e-6
            raw.extend(rows(tags,k,actual,y,fixed))
    t=pd.DataFrame(raw)
    assert len(t)==len(index)*20*11
    return t,calls


def report(raw,path):
    metrics=("mse","dynamic","mean_field","lag1","lag4","fluctuation","fluct_corr")
    table=raw.groupby(META_FIELDS)[list(metrics)].mean()
    for k,use in (("first",raw.lead.eq(1)),("early5",raw.lead.le(5)),("late5",raw.lead.ge(16))):
        table[k]=raw[use].groupby(META_FIELDS).mse.mean()
    f=table.reset_index()
    f.to_csv(path/"files.csv.gz",index=False)
    f.groupby(["domain","stratum","arm","file"])[[*METRICS,"fluctuation","fluct_corr"]].mean().groupby(
        level=["domain","stratum","arm"]).mean().to_csv(path/"absolute.csv")
    scores=[]
    for (domain,stratum),a in f.groupby(["domain","stratum"]):
        for method in ARMS:
            for ref in sorted(set(a.arm)-{method}):
                for metric in METRICS:
                    z=paired(a[a.arm.isin((method,ref))],metric,"arm",method,ref)
                    if z:
                        scores.append(dict(domain=domain,stratum=stratum,arm=method,reference=ref,metric=metric,**z))
    pd.DataFrame(scores).to_csv(path/"paired.csv",index=False)
    curve=raw.groupby([*META_FIELDS,"lead"]).mse.mean().groupby(
        level=["domain","stratum","rate","arm","lead"]).mean().reset_index()
    curve.to_csv(path/"curves.csv",index=False)
    variants=dict(native="Native DiPred",simple_refit="SimpleRes refit",prior_final="Prior direct",
                  strong_state_history="Strong history",learned_tangent="Learned tangent",
                  wrong_time_tangent="Wrong-time input",matched_direct="Matched direct",no_native_direct="X-only refit")
    for (domain,stratum,rate),a in curve.groupby(["domain","stratum","rate"]):
        if domain in ("source","rayleigh_benard","numerical_cylinder"):
            v=a[a.arm.isin(variants)].pivot(index="lead",columns="arm",values="mse")
            render(v,variants,path/f"{domain}_{stratum}_r{rate}")


def main(output,seed,steps):
    device()
    helper=Support()
    historical=XOnlyCenter()
    train,i,old=load_registered(FIT,historical,helper)
    activity,j,p=load_activity("fit")
    native=Native()
    configure()
    registered=set(zip(i.domain,i.file))|set(zip(j.domain,j.file))
    stat={k:scales(train,i,HISTORY if k=="no_native_direct" else ANCHOR) for k in ARMS}
    a,b=pack(train,helper),pack(activity,helper)
    del train,activity
    draw=prepare_draws(i,j,steps,seed)
    store=output/str(seed)
    store.mkdir(parents=True,exist_ok=True)
    models={m:fit_one(m,(a,b),(i,j),draw,stat[m],native,seed,store) for m in ARMS}
    del a,b
    log=dict(code=digest(Path(__file__)),native=digest(CHECKPOINT),fit_files=sorted(registered),
             models={k:v[1] for k,v in models.items()},
             train_draw=hashlib.sha256(b"".join((u.tobytes()+v.tobytes()) for u,v in draw)).hexdigest(),
             train_windows=[len(i),len(j)],train_sources=[old,p],fixed_scale=stat,teacher=False,
             in_window_signed_observed_errors=True,confirmation_opened=0,panels={})
    (store/"fit_receipt.json").write_text(json.dumps(log,indent=2)+"\n")
    for panel in ("activity","canonical"):
        if panel=="activity":
            data,idx,identity=load_activity("development")
        else:
            data,idx,identity=load_registered(VALID,historical,helper)
            idx["stratum"]="canonical"
        assert registered.isdisjoint(zip(idx.domain,idx.file))
        configure()
        raw,calls=evaluate(data,idx,models,native,helper)
        dest=store/panel
        dest.mkdir(exist_ok=True)
        raw.to_csv(dest/"physical_leads.csv.gz",index=False)
        report(raw,dest)
        log["panels"][panel]=dict(windows=len(idx),native_tangent_denoises=calls,identity=identity)
        print("Learned perturbation evaluated on",len(idx),panel,"windows",flush=True)
    (store/"receipt.json").write_text(json.dumps(log,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUT)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=300)
    params=p.parse_args()
    main(params.output,params.seed,params.steps)
