"""Fit matched confidence actions with a frozen physical-lead energy budget."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from cf_archive import HERE, SEEDS, read_cache
from confidence_model import Confidence, input_fields
from cylinder_data import BASE, ID
from fit_confidence import OUT as CALIB, clock_apply, legal, tag
from fit_cylinder_state import normalization, schedule, verify_clock
from fit_material import METRICS, set_device
from kinematics_data import digest
from motion_controls import RESULTS as MOTION
from physical_metrics import rows
from sequence_model import low, synthesize

OUT=HERE/"direction"
AT=(240,480)
ARMS={"rotate_aligned":("rotate","aligned"),"rotate_observed":("rotate","observed"),
      "redistribute_aligned":("redistribute","aligned"),"redistribute_observed":("redistribute","observed")}
METRIC=("mse","first","early5","late5","dynamic","lag1","lag4")
LABELS=dict(native="Native",spatial_midpoint="Frozen spatial point",frozen_motion="Frozen motion state",
            fit_clock="Fitted lead weights",rotate_aligned="Rotation with errors",rotate_observed="Rotation with observations",
            redistribute_aligned="Redistribution with errors",redistribute_observed="Redistribution with observations")


def action(center,delta,c,proposal,method):
    base=center+delta*c
    if method=="rotate":
        d=low(delta)
        angle=(proposal-1)*(torch.pi/2)
        orth=torch.cat((-d[:,1:2],d[:,:1]),dim=1)
        jump=(angle.cos()-1)*d+angle.sin()*orth
        return base+synthesize(jump)*c
    reweight=(.5+.5*proposal).repeat_interleave(2,dim=-2).repeat_interleave(2,dim=-1)
    rel=delta*reweight
    axes=(1,3,4)
    normalization=(delta.square().sum(axes,keepdim=True)/rel.square().sum(axes,keepdim=True).clamp_min(1e-22)).sqrt()
    return base+(rel*normalization-delta)*c


def clock_grid(index,center,learned):
    decoded={int(k):v for k,v in learned.items()}
    return center.new_tensor([decoded[int(r)] for r in index.rate])[:,None,:,None,None]


def fit(part,delta,center,truth,c,scale,draw,seed,method,folder,mode):
    torch.manual_seed(seed)
    m=Confidence().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0005)
    history,local=part
    weights, stats={},[]
    for s,ids in enumerate(draw,1):
        opt.zero_grad(set_to_none=True)
        g=m(history[ids],local[ids])
        point=action(center[ids],delta[ids],c[ids],g,method)
        if s==1:
            assert torch.equal(point,center[ids]+delta[ids]*c[ids])
        err=(truth[ids]-point).square().mean((1,3,4))
        loss=(err.mean(1)/scale[ids]).mean()
        loss.backward()
        magnitude=torch.nn.utils.clip_grad_norm_(m.parameters(),3.)
        a=m.query.weight.grad.norm()
        b=m.support.weight.grad.norm()
        if s==4:
            assert a>0 and b>0
        opt.step()
        with torch.no_grad():
            line=torch.stack((loss,err.mean(),err[:,0].mean(),err[:,:5].mean(),err[:,-5:].mean(),
                              g.mean(),g.var(),magnitude,a,b)).cpu().tolist()
        assert np.isfinite(line).all()
        stats.append((s,*line))
        if s in AT:
            path=folder/f"{mode}_{s}.pt"
            torch.save(m.state_dict(),path)
            weights[str(s)]=digest(path)
            print(seed,mode,s,"physical",line[1],flush=True)
    names=("update","loss","mse","first","early5","late5","gate_mean","gate_var","grad","query","support")
    pd.DataFrame(stats,columns=names).to_csv(folder/f"{mode}_training.csv",index=False)
    return dict(weights=weights,parameters=sum(x.numel() for x in m.parameters()),
                zero_offset_init=True,step4_gradient=stats[3][-2:])


def restore(folder,arm,checkpoint,spec):
    path=folder/f"{arm}_{checkpoint}.pt"
    assert digest(path)==spec["weights"][str(checkpoint)]
    m=Confidence().cuda().eval()
    m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return m


@torch.inference_mode()
def infer(model,part,center,delta,c,method):
    a,b=part
    g=torch.cat([model(s,f) for s,f in zip(a.split(8),b.split(8))])
    result=action(center,delta,c,g,method)
    old=(delta*c).square().sum((1,3,4))
    new=(result-center).square().sum((1,3,4))
    return result,float((new-old).abs().max())


def report(tab):
    key=[*ID,"checkpoint","seed","arm"]
    assert not tab.duplicated([*key,"lead"]).any()
    assert tab.groupby(key).lead.nunique().eq(20).all()
    tab.to_csv(OUT/"physical_leads.csv.gz",index=False)
    ref=tab.assign(first=tab.mse.where(tab.lead.eq(1)),early5=tab.mse.where(tab.lead.le(5)),late5=tab.mse.where(tab.lead.ge(16)))
    keys=["panel","rate","checkpoint","file","role","domain","arm","seed"]
    files=ref.groupby(keys)[list(METRICS)].mean()
    files.to_csv(OUT/"physical_files.csv")
    own=files.groupby(level=keys[:-1]).mean().reset_index()
    shared=tab[(tab.rate.eq(1)&tab.lead.mod(2).eq(0))|(tab.rate.eq(2)&tab.lead.le(10))]
    common=shared.groupby(keys).mse.mean().groupby(level=keys[:-1]).mean().reset_index()
    tested=[]
    for scope,data,metrics in (("whole",own,METRIC),("common_clock",common,("mse",))):
        for (panel,rate,step),g in data.groupby(keys[:3]):
            for a in ("fit_clock",*ARMS):
                for b in sorted(set(g.arm)-{a}):
                    subset=g[g.arm.isin((a,b))]
                    for m in metrics:
                        p=paired(subset,m,"arm",a,b)
                        means=subset.groupby("arm")[m].mean()
                        tested.append(dict(panel=panel,rate=rate,checkpoint=step,scope=scope,arm=a,reference=b,metric=m,
                                           absolute=means[a],ref_absolute=means[b],**p))
    pd.DataFrame(tested).to_csv(OUT/"paired.csv",index=False)
    lines=tab.groupby([*keys,"lead"]).mse.mean().groupby(level=["panel","rate","checkpoint","arm","lead"]).mean().reset_index()
    lines.to_csv(OUT/"curves.csv",index=False)
    for (panel,rate),z in lines[lines.checkpoint.eq(AT[-1])].groupby(["panel","rate"]):
        graph=z.pivot(index="lead",columns="arm",values="mse")
        assert len(graph)==20
        render(graph,LABELS,OUT/f"{panel}_rate{rate}")


def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    plans=iter(read_cache())
    role,bank,index,cache=next(plans)
    assert role=="fit"
    center,y=bank[BASE],bank["y"]
    mp=json.loads((MOTION/"receipt.json").read_text())
    factors={int(k):v for k,v in mp["input_scale"].items()}
    ref=json.loads((CALIB/"receipt.json").read_text())
    assert ref["source_archive"]==digest(HERE/"archive_receipt.json")
    _,scales=normalization(bank,index)
    claims={}
    for seed in SEEDS:
        path=OUT/str(seed)
        path.mkdir(exist_ok=True)
        d=cache[tag("support",seed,True)]
        clock=clock_grid(index,center,ref["models"][str(seed)]["clock"]["fit_clock"])
        draw=schedule(index,seed,AT[-1])
        result={}
        for arm,(method,evidence) in ARMS.items():
            result[arm]=fit(input_fields(legal(bank),d,index,evidence,factors),d,center,y,
                            clock,scales,draw,seed,method,path,arm)
        assert len({v["parameters"] for v in result.values()})==1
        claims[str(seed)]=dict(heads=result,order=hashlib.sha256(np.stack(draw).tobytes()).hexdigest())
    records=[]
    worst=0.
    for role,b,index,cache in plans:
        verify_clock(index,b)
        c,y=b[BASE],b["y"]
        meta=index[list(ID)].to_dict("records")
        for seed in SEEDS:
            d=cache[tag("support",seed,False)]
            clock={int(k):v for k,v in ref["models"][str(seed)]["clock"]["fit_clock"].items()}
            cv=clock_grid(index,c,clock)
            frozen,_=clock_apply(clock,index,c,d)
            args={e:input_fields(legal(b),d,index,e,factors) for e in ("aligned","observed")}
            for step in AT:
                all={"fit_clock":frozen,"frozen_motion":c+d,"native":b["native"],BASE:c,
                     "simple_refit":b["simple_refit"]}
                for arm,(m,e) in ARMS.items():
                    head=restore(OUT/str(seed),arm,step,claims[str(seed)]["heads"][arm])
                    all[arm],error=infer(head,args[e],c,d,cv,m)
                    worst=max(worst,error)
                for name,field in all.items():
                    records.extend(dict(r,checkpoint=step,seed=seed) for r in rows(meta,name,field,y,c))
    assert worst<3e-5,worst
    table=pd.DataFrame(records)
    report(table)
    receipt=dict(code=digest(Path(__file__)),calibration=digest(CALIB/"receipt.json"),archive=digest(HERE/"archive_receipt.json"),
                 model=digest(HERE/"confidence_model.py"),heads=claims,steps=list(AT),physical_leads=len(table),
                 maximum_absolute_frame_energy_error=worst,new_native_calls=0,independent_confirmation_opened=0)
    (OUT/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("Verified identical correction energy and full physical leads",len(table),flush=True)


if __name__=="__main__":
    main()
