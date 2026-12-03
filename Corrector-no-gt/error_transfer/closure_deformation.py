"""Screen position and value corrections on held pixels and actual DiPred releases."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from flow import CHECKPOINT, Native, sha
from .data import Episodes, ROOT, groups
from .field_warp import warp
from .local_pulse_credit import FRAMES, Trajectory
from .matched_full_score import load
from .parent_innovation_denoising_score import gain_difference

TAG = "closure_deformation"
R = ROOT/"results"
PULSES = (20,80,160)
HORIZON = 220
TILES = (5,4,8)
STEPS = 20
SHIFT_PX = 2.
AMPLITUDE = .25
ADDITIVE = 2.5
BATCH = 4
OPERATORS = {"position":("position",),"amplitude":("amplitude",),"additive":("additive",),
             "geometry":("position","amplitude"),"numeric":("additive","amplitude")}
FITS = (*(("current",k) for k in OPERATORS),("joint","geometry"),("joint","numeric"))


def valid_area(initial):
    """Avoid sampling across the measured support or cropping boundary."""
    measured = initial.abs().gt(0).any(1,keepdim=True).any(2)
    outside = (~measured).float()
    pad = int(SHIFT_PX)
    closed = F.max_pool2d(F.pad(outside,(pad,pad,pad,pad),value=1.),2*pad+1,stride=1)
    return closed.eq(0).unsqueeze(2)


def coefficients(value, field, support, unit, operations):
    d = F.interpolate(value.tanh(),size=field.shape[-3:],mode="trilinear",align_corners=True)*support
    scales = {"position":SHIFT_PX,"amplitude":AMPLITUDE,"additive":ADDITIVE*unit}
    return {k:v*scales[k] for k,v in zip(operations,d.split(2,dim=1))}


def render(field, tools, mode="fitted"):
    shift = tools.get("position")
    moved = field
    if shift is not None and mode!="flat":
        if mode=="opposite":
            moved = warp(field,-shift)
        elif mode=="symmetric":
            moved = .5*(warp(field,shift)+warp(field,-shift))
        elif mode=="reverse_time":
            moved = warp(field,shift.flip(2))
        else:
            moved = warp(field,shift)
    return moved*(1.+tools.get("amplitude",0.))+tools.get("additive",0.)


def pixel_masks(field):
    phase,y,x=torch.meshgrid(*(torch.arange(n,device=field.device) for n in field.shape[-3:]),indexing="ij")
    fit=(phase%2==0)&((y+x)%2==0)
    held=(phase%2==1)&((y+x)%2==1)
    assert not (fit&held).any()
    return fit,held


def loss(pred,truth,mask=None):
    e = (pred-truth).square()
    if mask is not None:
        return e[:,:,mask].mean((1,2))
    return e.mean((1,2,3,4))


def optimize(anchor, trace, context, field, present, following, base_child, support, unit, t, method, objective):
    operations=OPERATORS[method]
    fit,_=pixel_masks(field)
    with torch.enable_grad():
        latent=field.new_zeros((len(field),2*len(operations),*TILES)).requires_grad_()
        opt=torch.optim.Adam([latent],lr=.12)
        u=unit.flatten().square()
        best=loss(field,present,fit)/u
        if objective=="joint":
            best=.5*(best+loss(base_child,following,fit)/u)
        chosen=latent.detach().clone()
        for j in range(STEPS+1):
            coeff=coefficients(latent,field,support,unit,operations)
            estimate=render(field,coeff)
            error=loss(estimate,present,fit)/u
            if objective=="joint":
                next_field,_=trace.issue(anchor,context,estimate,t+FRAMES)
                error=.5*(error+loss(next_field,following,fit)/u)
            with torch.no_grad():
                improved=error<best
                chosen=torch.where(improved.reshape(-1,1,1,1,1),latent.detach(),chosen)
                best=torch.minimum(best,error.detach())
            if j!=STEPS:
                opt.zero_grad(set_to_none=True)
                error.mean().backward()
                assert latent.grad is not None and latent.grad.isfinite().all()
                opt.step()
    return coefficients(chosen,field,support,unit,operations),best*u


def snapshots(model,trace,seq,ctx):
    h=seq[:,:,:FRAMES].contiguous()
    fields=[]
    for t in range(0,HORIZON,FRAMES):
        h,_=trace.issue(model,ctx,h,t)
        fields.append(h)
    return fields


def physical_change(q,r,y,z):
    # Compare the change from late parent frames to the beginning of its child.
    delta = (r[:,:,:5]-q[:,:,-5:])-(z[:,:,:5]-y[:,:,-5:])
    return delta.square().mean((1,2,3,4))


def measurement(q,r,s,truth,held,tools,fit):
    y0,y1,y2=truth
    zeros=q.new_zeros(len(q))
    displacement=tools.get("position")
    if displacement is not None:
        norm=displacement.square().sum(1).mean((1,2,3)).sqrt()
        varying=(displacement-displacement.mean(2,keepdim=True)).square().sum(1).mean((1,2,3)).sqrt()
    else:
        norm,varying=zeros,zeros
    gain=tools.get("amplitude")
    numeric=tools.get("additive")
    return dict(parent=loss(q,y0),parent_held=loss(q,y0,held),next=loss(r,y1),
                next_held=loss(r,y1,held),third=loss(s,y2),boundary=physical_change(q,r,y0,y1),
                shift_rms=norm,shift_time_rms=varying,fit=fit,
                gain_rms=gain.square().mean((1,2,3,4)).sqrt() if gain is not None else zeros,
                additive_rms=numeric.square().mean((1,2,3,4)).sqrt() if numeric is not None else zeros)


def selected_cases(data,role,seed):
    prepared=data.cases(HORIZON,role,seed)
    if role=="dev":
        return prepared
    sampled={}
    for row in prepared:
        sampled.setdefault(row["re"],row)
    return list(sampled.values())


@torch.no_grad()
def scan(native,data,seed,role):
    anchor,digest,_=load(native,"independent",seed)
    anchor.requires_grad_(False)
    cases=selected_cases(data,role,seed)
    outputs=[]
    counter={"natural":0,"fitting":0,"interventions":0}
    with Trajectory(native) as trace:
        for b,group in enumerate(groups(cases,BATCH)):
            seq=data.load(group,HORIZON)
            prefix=seq[:,:,:FRAMES].contiguous()
            ctx=anchor.prepare(prefix)
            support=valid_area(prefix)
            assert support.flatten(1).any(1).all()
            previous=trace.calls
            natural=snapshots(anchor,trace,seq,ctx)
            counter["natural"]+=trace.calls-previous
            for t in PULSES:
                j=t//FRAMES
                p,r,s=natural[j:j+3]
                truth=[seq[:,:,t+(i+1)*FRAMES:t+(i+2)*FRAMES] for i in range(3)]
                selected,held=pixel_masks(p)
                rows=[("none","base","baseline",measurement(p,r,s,truth,held,{},loss(p,truth[0],selected)))]
                for objective,operator in FITS:
                    previous=trace.calls
                    tools,fit=optimize(anchor,trace,ctx,p,truth[0],truth[1],r,support,ctx[1],t,operator,objective)
                    counter["fitting"]+=trace.calls-previous
                    modes=("fitted","opposite","symmetric","reverse_time","flat") if operator=="geometry" else ("fitted",)
                    for mode in modes:
                        previous=trace.calls
                        delta=render(p,tools,mode)
                        assert torch.equal(delta.masked_select(~support),p.masked_select(~support))
                        child,_=trace.issue(anchor,ctx,delta,t+FRAMES)
                        successor,_=trace.issue(anchor,ctx,child,t+2*FRAMES)
                        counter["interventions"]+=trace.calls-previous
                        rows.append((objective,operator,mode,measurement(delta,child,successor,truth,held,tools,fit)))
                for objective,operator,mode,probe in rows:
                    assert all(torch.isfinite(x).all() for x in probe.values())
                    for i,case in enumerate(group):
                        outputs.append(dict(seed=seed,role=role,file=case["file"],origin=case["start"],
                                            condition=case["re"],t=t,objective=objective,operator=operator,mode=mode,
                                            valid_fraction=float(support[i].float().mean()),
                                            **{k:float(v[i]) for k,v in probe.items()}))
            print(seed,role,b+1,"batches",counter,flush=True)
    assert trace.calls==sum(counter.values())
    assert counter["natural"]==len(cases)*(HORIZON//FRAMES)*4
    assert counter["fitting"]==len(cases)*len(PULSES)*2*(STEPS+1)*4
    assert counter["interventions"]==len(cases)*len(PULSES)*(len(FITS)+8)*8
    path=R/f"{TAG}_{role}_{seed}"
    pd.DataFrame(outputs).to_csv(str(path)+"_files.csv.gz",index=False)
    meta=dict(seed=seed,role=role,cases=len(cases),horizon=HORIZON,pulses=PULSES,tile=TILES,steps=STEPS,
              channels_per_operator=2,backbone=sha(CHECKPOINT),weight_sha256=digest,code=sha(Path(__file__)),calls=counter)
    Path(str(path)+"_budget.json").write_text(json.dumps(meta,indent=2)+"\n")
    return outputs


def summary(roles,seeds):
    frames=[pd.read_csv(R/f"{TAG}_{role}_{s}_files.csv.gz") for role in roles for s in seeds
            if (R/f"{TAG}_{role}_{s}_files.csv.gz").is_file()]
    data=pd.concat(frames,ignore_index=True)
    data["arm"]=data.objective+"_"+data.operator+"_"+data["mode"]
    paired,report=[],[]
    effects=("parent","parent_held","next","next_held","third","boundary")
    ids=["condition","file"]
    for (s,role),chunk in data.groupby(["seed","role"]):
        for arm,d in chunk.groupby("arm"):
            re=d.groupby(ids)[list(effects)+["shift_rms","shift_time_rms","gain_rms","additive_rms"]].mean().groupby(level=0).mean()
            for c,m in [("equal_Re",re.mean()),*re.iterrows()]:
                report.append(dict(seed=s,role=role,arm=arm,condition=c,**m.to_dict()))
        for metric in effects:
            wide=chunk.groupby([*ids,"arm"])[metric].mean().unstack("arm")
            for a in wide.columns:
                if a=="none_base_baseline":
                    continue
                controls=["none_base_baseline"]
                if a.endswith("_geometry_fitted"):
                    obj=a.split("_")[0]
                    controls.extend([f"{obj}_numeric_fitted",*(f"{obj}_geometry_{k}" for k in
                                    ("symmetric","opposite","reverse_time","flat"))])
                for c in controls:
                    v=(-wide).assign(field_energy=wide[c])
                    paired.append(dict(seed=s,role=role,metric=metric,candidate=a,control=c,
                                       **gain_difference(v,a,c)))
    table=pd.DataFrame(paired)
    table.to_csv(R/f"{TAG}_paired.csv",index=False)
    pd.DataFrame(report).to_csv(R/f"{TAG}_summary.csv",index=False)
    print(table.query('role=="dev" and candidate=="joint_geometry_fitted"').round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("scan","summary"))
    p.add_argument("--seeds",nargs="+",type=int,default=(42,7))
    p.add_argument("--roles",nargs="+",choices=("fit","dev"),default=("dev","fit"))
    a=p.parse_args()
    if a.task=="summary":
        summary(a.roles,a.seeds)
    else:
        native=Native()
        for role in a.roles:
            data=Episodes("dipred",role)
            for s in a.seeds:
                scan(native,data,s,role)
