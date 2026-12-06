"""Measure real neural correction skill with one initial-latent tangent as a legal input."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from episode_data import Support
from fit_modal import schedule, weights
from flow import configure
from kinematics_data import device, digest
from latent_tangent_probe import generator, jvp, unit
from local_data import load_pool
from noise_span_probe import bank, basis, remove
from oracle_panel import patch, unpatch
from physical_metrics import rows
from projected_phase import report, select, short_issues, slices
from readout_data import FIT, VALID
from signed_transition import relative_steps
from state_data import CHECKPOINT, Native


HERE=Path(__file__).resolve().parent
OUT=HERE/"tangent_neural"
ARMS=("conditioned","normal","shifted","single_difference")
LABELS=dict(native="Native DiPred",fixed="Frozen combination",prior_final="Strong point",
            simple_refit="SimpleRes refit",conditioned="Observed-error tangent",normal="Normal tangent",
            shifted="Mistimed tangent",single_difference="Deterministic direction",strong_state_history="Strong history")


def midpoint(e):
    return e-e.mean(2,keepdim=True)


def usable(d,common,unit):
    p=remove(bank([d],5),common)[0].float()
    sigma=p.square().mean(-1,keepdim=True).sqrt()
    v=p/sigma.clamp_min(2e-7)*unit[:,None,None,None,None]
    v=v*(sigma>2e-7)
    return v


def field_features(x,h,c,b,z):
    last=x[:,:,-1:]
    recent=last-x[:,:,-5:-4]
    sc=(x[:,:,-8:].diff(dim=2)).square().mean((1,2,3,4)).sqrt().clamp_min(2e-5)
    u=sc[:,None,None,None,None]
    now=z.reshape(len(z),2,3,4,32,64).mean(2).mean(2,keepdim=True)
    f=(c-last,b-c,h-c,relative_steps(c,last),relative_steps(b,last),
       recent.expand_as(c),now.expand_as(c))
    t=torch.linspace(0,1,20,device=x.device).view(1,1,20,1,1).expand(len(x),1,20,32,64)
    return torch.cat((*[(d/u).asinh() for d in f],t),dim=1),sc


class TangentReadout(nn.Module):
    def __init__(self,width=18):
        super().__init__()
        self.ingress=nn.Conv3d(17,width,(1,3,3),stride=(1,2,2),padding=(0,1,1))
        self.layers=nn.ModuleList(nn.Conv3d(width,width,(3,3,3),padding=1) for _ in range(2))
        self.direct=nn.Conv3d(width,8,1)
        self.gain=nn.Conv3d(width,1,1)
        for node in (self.direct,self.gain):
            nn.init.zeros_(node.weight)
            nn.init.zeros_(node.bias)

    def forward(self,f,guide,scale):
        direction=unpatch(guide,5)/scale[:,None,None,None,None]
        state=F.silu(self.ingress(torch.cat((f,direction.asinh()),dim=1)))
        for transform in self.layers:
            state=state+F.silu(transform(state))
        decoded=self.direct(state).transpose(1,2)
        velocity=F.pixel_shuffle(decoded,2).transpose(1,2).float()*scale[:,None,None,None,None]
        coeff=1.5*self.gain(F.avg_pool3d(state,(5,4,8))).squeeze(1).float().tanh()
        d=unpatch(guide*coeff.unsqueeze(-1),5)
        return midpoint(velocity+d),state,d


@torch.no_grad()
def pack(data,index,helper,native):
    pieces={}
    drift=0.
    calls=dict(conditioned=0,normal=0)
    schedule_seen=[]
    hook=native.net.net.register_forward_pre_hook(lambda _net,args:schedule_seen.append(int(args[1][0])))
    try:
        for s in slices(len(index),batch=10):
            x,h,c,b=(data[k][s] for k in ("x","h","combo","native"))
            residual=short_issues(x,helper)
            blocks=residual.unflatten(2,(3,4))
            increment=(blocks-blocks.mean(3,keepdim=True)).flatten(2,3)
            l=unit(torch.cat((increment,increment[:,:,4:]),dim=2))
            condition=(x-native.mean)/native.std
            directions=[]
            for arm,t in (("conditioned",l),("normal",generator(condition))):
                schedule_seen.clear()
                primal,v=jvp(native,condition,t)
                assert schedule_seen==[99,66,33,0]
                calls[arm]+=4*len(x)
                drift=max(drift,float((primal-b).abs().max()))
                directions.append(v)
            e,n=directions
            distort=e.unflatten(2,(4,5)).roll(2,dims=3).flatten(2,3)
            point=relative_steps(b,x[:,:,-1:])
            common,_=basis(bank([b-c,h-c],5))
            v,scale=field_features(x,h,c,b,residual)
            fields=dict(f=v,scale=scale)
            fields.update({k:usable(d,common,scale) for k,d in zip(ARMS,(e,n,distort,point))})
            for k,d in fields.items():
                pieces.setdefault(k,[]).append(d)
    finally:
        hook.remove()
    assert all(v==4*len(index) for v in calls.values())
    assert drift<.0015,drift
    print("Prepared",len(index),"canonical/activity histories, max point precision drift",drift,flush=True)
    return dict(**{k:torch.cat(v) for k,v in pieces.items()},c=data["combo"],y=data["y"]),dict(calls=calls,primal_error=drift)


def train(a,d,e,order,scale,output,seed):
    torch.manual_seed(seed)
    m=TangentReadout().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.0005)
    logs=[]
    for idx,(i,j) in enumerate(order):
        f,s,guide,c,y=(torch.cat((d[k][i],e[k][j])) for k in ("f","scale",a,"c","y"))
        factor=torch.cat((scale[0][i],scale[1][j]))
        with torch.autocast("cuda",dtype=torch.bfloat16):
            p,z,term=m(f,guide,s)
        err=c+p-y
        lead=err.square().mean((1,3,4))
        loss=(lead.mean(1)/factor).mean()
        if idx==0:
            assert torch.equal(c+p,c)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(m.parameters(),3)
        opt.step()
        with torch.no_grad():
            logs.append(dict(step=idx+1,loss=float(loss),mse=float(lead.mean()),first=float(lead[:,0].mean()),
                             early5=float(lead[:,:5].mean()),late5=float(lead[:,15:].mean()),
                             gradient=float(grad),hidden_gradient=float(m.ingress.weight.grad.norm()),
                             tangent_gradient=float(m.gain.weight.grad.norm()),state_variance=float(z.float().var(2).mean()),
                             increment=float(p.square().mean()),tangent_energy=float(term.square().mean()),
                             mean_drift=float(p.mean(2).abs().max())))
        if (idx+1)%150==0:
            print(a,idx+1,round(float(loss),7),flush=True)
    info=pd.DataFrame(logs)
    assert np.isfinite(info.to_numpy()).all()
    assert info.increment.iloc[0]==0 and info.increment.iloc[1]>0
    assert info.hidden_gradient.iloc[1:6].max()>0 and info.tangent_gradient.iloc[:6].max()>0
    assert info.mean_drift.max()<2e-6
    info.to_csv(output/f"{a}_training.csv",index=False)
    pt=output/f"{a}.pt"
    torch.save(m.state_dict(),pt)
    r=dict(weights=digest(pt),seed=seed,updates=len(order),parameters=sum(p.numel() for p in m.parameters()))
    return m.eval(),r


@torch.inference_mode()
def test(models,index,data):
    output=[]
    for sl in slices(len(index),batch=12):
        c,y=(data[k][sl] for k in ("c","y"))
        info=[dict(t,anchor="ordinary") for t in index.iloc[sl].to_dict("records")]
        output.extend(rows(info,"fixed",c,y,c))
        for key,(net,_) in models.items():
            with torch.autocast("cuda",dtype=torch.bfloat16):
                d,_,j=net(data["f"][sl],data[key][sl],data["scale"][sl])
            assert d.isfinite().all() and float(d.mean(2).abs().max())<2e-6
            bias=(j*(y-c)).flatten(1).mean(1).tolist()
            energy=j.square().flatten(1).mean(1).tolist()
            tags=[dict(k,explicit_dot=b,explicit_energy=e) for k,b,e in zip(info,bias,energy)]
            output.extend(rows(tags,key,c+d,y,c))
    t=pd.DataFrame(output)
    assert len(t)==len(index)*100
    return t


def main(steps,output,seed):
    device()
    helper=Support()
    base,index,old=load_pool(FIT)
    activity,t,ref=select("fit")
    native=Native()
    assert len(index)==2199 and len(t)==90
    fit_files=set(zip(index.domain,index.file))|set(zip(t.domain,t.file))
    units=weights(base,index)
    scale=[torch.tensor([units[k] for k in frame.domain],device="cuda",dtype=torch.float32) for frame in (index,t)]
    a,na=pack(base,index,helper,native)
    b,nb=pack(activity,t,helper,native)
    del base,activity
    order=schedule(index,t,steps,seed)
    batch_key=hashlib.sha256(b"".join([i.tobytes()+j.tobytes() for i,j in order])).hexdigest()
    out=output/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    models={k:train(k,a,b,order,scale,out,seed) for k in ARMS}
    del a,b
    log=dict(code=digest(Path(__file__)),native=digest(CHECKPOINT),source_id=old,activity_cache=ref["cache_sha"],
             fit_windows=[2199,90],fit_native=[na,nb],models={k:m[1] for k,m in models.items()},
             fixed_train_units=units,draw_hash=batch_key,readout_seed=seed,no_distillation=True,
             theta_target_is_actual_velocity=True,confirmation_opened=0,panels={})
    for panel in ("activity","canonical"):
        if panel == "activity":
            data,idx,p=select("development")
            identity=p["cache_sha"]
        else:
            data,idx,identity=load_pool(VALID)
            idx["stratum"]="canonical"
        assert fit_files.isdisjoint(zip(idx.domain,idx.file))
        configure()
        d,rec=pack(data,idx,helper,native)
        raw=test(models,idx,d)
        p=out/panel
        p.mkdir(exist_ok=True)
        raw.to_csv(p/"physical_leads.csv.gz",index=False)
        report(raw,p,panel,"ordinary",arms=ARMS,labels=LABELS)
        log["panels"][panel]=dict(windows=len(idx),rows=len(raw),identity=identity,native=rec)
        print("Scored",len(idx),panel,"real full forecasts.",flush=True)
    (out/"receipt.json").write_text(json.dumps(log,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps",type=int,default=600)
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    main(args.steps,args.output,args.seed)
