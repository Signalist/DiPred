"""Learn signed derivative updates inside the unchanged four-step native point forecast."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from analyze_alignment import paired, render
from episode_data import Support
from fit_frozen import HERE, META_FIELDS, scales
from flow import configure
from frozen_inputs import DATA_FIELDS, HISTORY, load_activity, load_registered
from history_basis import XOnlyCenter
from kinematics_data import device, digest
from learned_perturbation import ANCHOR, Proposal, prepare_draws, pack, make_inputs
from latent_tangent_probe import STEPS
from perturbation_smoke import center
from physical_metrics import rows
from projected_phase import slices
from readout_data import FIT, VALID
from score_calibrator import METRICS
from state_data import CHECKPOINT, Native


OUT=HERE/"partial"
ARMS=("stage_tangent","history_context_tangent","mistimed_stage_tangent","direct_stage")
LABELS=dict(native="Native DiPred",simple_refit="SimpleRes refit",prior_final="Prior neural",
            strong_state_history="Strong history",stage_tangent="Stage-conditioned tangent",
            history_context_tangent="Observation-conditioned tangent",mistimed_stage_tangent="Wrong-time stage input",
            direct_stage="Matched direct stage")


class StageProposal(Proposal):
    def __init__(self,width=24):
        super().__init__(width)
        self.first=nn.Conv2d(107,width,3,padding=1)


def stage_map(arm,net,native,observed,error):
    aux,scale=make_inputs(observed,error,arm=="mistimed_stage_tangent")
    cond=(observed-native.mean)/native.std
    last=cond[:,:,-1:]
    t=torch.arange(1,21,device=cond.device,dtype=cond.dtype).view(1,1,20,1,1)
    drift=last+t*(last-cond[:,:,-5:-4])/4
    direct=[]
    ad=torch.autograd.forward_ad
    with ad.dual_level():
        z=torch.zeros_like(cond)
        for k,iteration in enumerate(reversed(range(4))):
            alpha=native.net.abar[iteration]
            time_index=torch.full((len(cond),),STEPS[k],dtype=torch.long,device=cond.device)
            clean=native.net.net(z,time_index,cond)
            eps=(z-alpha.sqrt()*clean)/(1-alpha).sqrt()
            old=native.net.abar[iteration-1] if iteration else z.new_tensor(1.)
            z=old.sqrt()*clean+(1-old).sqrt()*eps
            if k <= 1:
                primal=ad.unpack_dual(clean).primal.detach()
                field=drift if arm=="history_context_tangent" else primal
                time_token=aux.new_full((len(aux),1,32,64),STEPS[k]/99)
                state=((field-last).flatten(1,2)).asinh()
                change=net(torch.cat((aux,state,time_token),dim=1))
                if arm=="direct_stage":
                    direct.append(change)
                else:
                    current,derivative=ad.unpack_dual(z)
                    update=2*change
                    next_delta=update if derivative is None else derivative+update
                    z=ad.make_dual(current,next_delta)
        primal,tangent=ad.unpack_dual(z*native.std+native.mean)
    if arm=="direct_stage":
        delta=2.5*(direct[0]+direct[1])*.5*scale[:,None,None,None,None]
    else:
        assert tangent is not None
        delta=tangent
    return center(delta),primal


def learn(arm,train,index,schedule,scale,native,seed,out):
    torch.manual_seed(seed)
    net=StageProposal().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0005)
    a,b=train
    units=[torch.tensor([scale[d] for d in i.domain],device="cuda",dtype=torch.float32) for i in index]
    traces=[]
    max_primal=0.
    n_steps=0
    seen=[]
    hook=native.net.net.register_forward_pre_hook(lambda _m,args:seen.append(int(args[1][0])))
    try:
        for it,(i,j) in enumerate(schedule):
            x,e,base,q,y=(torch.cat((a[k][i],b[k][j])) for k in ("x","e","s","b","y"))
            u=torch.cat((units[0][i],units[1][j]))
            seen.clear()
            delta,primal=stage_map(arm,net,native,x,e)
            assert seen==list(STEPS)
            n_steps+=len(seen)*len(x)
            max_primal=max(max_primal,float((primal-q).abs().max()))
            assert max_primal<.0015
            v=base+delta
            if it==0:
                assert torch.equal(v,base)
            e2=(v-y).square().mean((1,3,4))
            loss=(e2.mean(1)/u).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step()
            traces.append(dict(step=it+1,loss=float(loss.detach()),mse=float(e2.detach().mean()),
                               first=float(e2[:,0].detach().mean()),early5=float(e2[:,:5].detach().mean()),
                               late5=float(e2[:,-5:].detach().mean()),gradient=float(grad),
                               hidden_gradient=float(net.first.weight.grad.norm()),
                               energy=float(delta.detach().square().mean()),
                               data_alignment=float((delta.detach()*(y-base)).mean())))
            if (it+1)%60==0:
                print(arm,it+1,traces[-1]["mse"],flush=True)
    finally:
        hook.remove()
    log=pd.DataFrame(traces)
    assert np.isfinite(log.to_numpy()).all()
    assert log.energy.iloc[0]==0 and log.hidden_gradient.iloc[1:6].max()>0
    assert all(p.grad is None for p in native.net.parameters())
    log.to_csv(out/f"{arm}_training.csv",index=False)
    path=out/f"{arm}.pt"
    torch.save(net.state_dict(),path)
    v=dict(weights=digest(path),trainable=sum(p.numel() for p in net.parameters()),steps=len(schedule),
           training_primal_evaluations=n_steps,max_primal_drift=max_primal)
    return net.eval(),v


@torch.no_grad()
def score(index,pool,models,helper,native):
    data=pack(pool,helper)
    records=[]
    for s in slices(len(index),batch=10):
        tags=[dict(a,anchor=ANCHOR) for a in index.iloc[s].to_dict("records")]
        c,y=data["s"][s],data["y"][s]
        for key in (*DATA_FIELDS,HISTORY):
            records.extend(rows(tags,key,pool[key][s],y,c))
        for m,(net,_) in models.items():
            v,q=stage_map(m,net,native,data["x"][s],data["e"][s])
            assert v.isfinite().all() and v.mean(2).abs().max()<2e-6
            assert (q-data["b"][s]).abs().max()<.0015
            records.extend(rows(tags,m,c+v,y,c))
    t=pd.DataFrame(records)
    assert len(t)==len(index)*20*11
    return t


def summary(raw,path):
    vals=["mse","dynamic","mean_field","lag1","lag4","fluctuation","fluct_corr"]
    t=raw.groupby(META_FIELDS)[vals].mean()
    for name,selector in (("first",raw.lead.eq(1)),("early5",raw.lead.le(5)),("late5",raw.lead.ge(16))):
        t[name]=raw[selector].groupby(META_FIELDS).mse.mean()
    file=t.reset_index()
    file.to_csv(path/"files.csv.gz",index=False)
    file.groupby(["domain","stratum","arm","file"])[[*METRICS,"fluctuation","fluct_corr"]].mean().groupby(
        level=["domain","stratum","arm"]).mean().to_csv(path/"absolute.csv")
    out=[]
    for (domain,stratum),a in file.groupby(["domain","stratum"]):
        for m in ARMS:
            for ref in sorted(set(a.arm)-{m}):
                for field in METRICS:
                    q=paired(a[a.arm.isin((m,ref))],field,"arm",m,ref)
                    if q:
                        out.append(dict(domain=domain,stratum=stratum,arm=m,reference=ref,metric=field,**q))
    pd.DataFrame(out).to_csv(path/"paired.csv",index=False)
    m=raw.groupby([*META_FIELDS,"lead"]).mse.mean().groupby(level=["domain","stratum","rate","arm","lead"]).mean().reset_index()
    m.to_csv(path/"curves.csv",index=False)
    for (domain,stratum,rate),a in m.groupby(["domain","stratum","rate"]):
        if domain in ("rayleigh_benard","numerical_cylinder","source"):
            v=a[a.arm.isin(LABELS)].pivot(index="lead",columns="arm",values="mse")
            render(v,LABELS,path/f"{domain}_{stratum}_r{rate}")


def main(output,seed,steps):
    device()
    helper=Support()
    history=XOnlyCenter()
    a,ia,source=load_registered(FIT,history,helper)
    b,ib,activity=load_activity("fit")
    n=Native()
    configure()
    scaling=scales(a,ia,ANCHOR)
    registered=set(zip(ia.domain,ia.file))|set(zip(ib.domain,ib.file))
    a,b=pack(a,helper),pack(b,helper)
    draw=prepare_draws(ia,ib,steps,seed)
    path=output/str(seed)
    path.mkdir(parents=True,exist_ok=True)
    models={arm:learn(arm,(a,b),(ia,ib),draw,scaling,n,seed,path) for arm in ARMS}
    del a,b
    proof=dict(code=digest(Path(__file__)),native=digest(CHECKPOINT),train_input=source,activity_cache=activity,
               train_windows=[len(ia),len(ib)],budget_per_online_case=4,readout_seed=seed,
               draw=hashlib.sha256(b"".join(i.tobytes()+j.tobytes() for i,j in draw)).hexdigest(),
               scales=scaling,models={k:v[1] for k,v in models.items()},
               updates_in_derivative_lane_only=True,training_target="actual_physical_future",
               confirmation_opened=0,panels={})
    (path/"fit_receipt.json").write_text(json.dumps(proof,indent=2)+"\n")
    for name in ("activity","canonical"):
        if name=="activity":
            d,index,source=load_activity("development")
        else:
            d,index,source=load_registered(VALID,history,helper)
            index["stratum"]="canonical"
        assert registered.isdisjoint(zip(index.domain,index.file))
        configure()
        raw=score(index,d,models,helper,n)
        p=path/name
        p.mkdir(exist_ok=True)
        raw.to_csv(p/"physical_leads.csv.gz",index=False)
        summary(raw,p)
        proof["panels"][name]=dict(windows=len(index),rows=len(raw),source=source)
        print("Stage-tangent controls scored",len(index),name,"real windows",flush=True)
    (path/"receipt.json").write_text(json.dumps(proof,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps",type=int,default=240)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--output",type=Path,default=OUT)
    args=p.parse_args()
    main(args.output,args.seed,args.steps)
