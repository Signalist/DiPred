"""Score genuine phase differences and forecast agreement on shared physical frames."""
import argparse
import json

import pandas as pd
import torch

from flow import Native
from .boundary_supervision import release
from .data import Episodes
from .history_perturbation_score import aggregate,runtime,score,summarize
from .origin_pair_training import (ARMS, CALIBRATION_BATCHES, FAR, LEARNERS, NEAR, PARTNERS, R, TAG,
                                    differences, origins, trained)
from .six_window_feedback import LEADS
from .output_residual_score import model_for as control
from .parent_innovation_denoising_score import gain_difference

BASES=(0,400)
OFFSETS=(0,NEAR,FAR,FAR+NEAR)
METRICS=("mse","native_mse","truth_energy","wave_mse","correction_energy","compensation")


def model_for(native,seed,arm,last=False,tag=TAG):
    if arm in ARMS:
        assert tag==TAG
        return trained(native,seed,arm,last)
    return control(native,arm,seed,"normal")


def quartet_cases(dev,horizon=200):
    for row in dev.rows:
        for base in BASES:
            if base+FAR+NEAR+20+horizon<=row["frames"]:
                yield [dict(row,start=base+i) for i in OFFSETS]


def energies(p,target,base):
    dims=(1,2,3,4)
    p_wave=p-p.mean(2,keepdim=True)
    t_wave=target-target.mean(2,keepdim=True)
    correction = p-base
    needed = target-base
    return torch.stack(((p-target).square().mean(dims),
                        needed.square().mean(dims),
                        target.square().mean(dims),
                        (p_wave-t_wave).square().mean(dims),
                        correction.square().mean(dims),
                        (correction*needed).mean(dims)),1).cpu().tolist()


@torch.inference_mode()
def phase(native,dev,seed,arm,last=False):
    horizon=200
    model,meta=model_for(native,seed,arm,last)
    tracker=[]
    records=[]
    calls=0
    def observe(_,args):
        nonlocal calls
        if not tracker:
            assert args[0].count_nonzero()==0
        tracker.append(int(args[1][0]))
        calls+=len(args[0])
    hook=native.net.net.register_forward_pre_hook(observe)
    count=0
    try:
        for cases in quartet_cases(dev,horizon):
            count+=1
            truth=dev.load(cases,horizon)
            h=truth[:,:,:20].contiguous()
            ctx=model.prepare(h)
            key=dict(file=cases[0]["file"],condition=cases[0]["re"],origin=cases[0]["start"])
            for t in range(0,horizon,20):
                tracker.clear()
                h,b=release(model,native,ctx,h,t)
                assert tracker==[99,66,33,0] and h.isfinite().all()
                y=truth[:,:,20+t:40+t]
                for name,links in PARTNERS.items():
                    p,q=map(list,zip(*links))
                    for j,vals in enumerate(energies(h[q]-h[p],y[q]-y[p],b[q]-b[p])):
                        records.append(dict(**key,t=t,kind=name,pair=j,
                            **dict(zip(METRICS,vals))))
                # The two near origins predict an overlapping subset at different lead times.
                p,q=map(list,zip(*PARTNERS["near"]))
                left,right=y[p,:,NEAR:],y[q,:,:-NEAR]
                assert torch.equal(left,right)
                overlap=h[p,:,NEAR:]-h[q,:,:-NEAR]
                raw=b[p,:,NEAR:]-b[q,:,:-NEAR]
                for j,vals in enumerate(energies(overlap,torch.zeros_like(overlap),raw)):
                    records.append(dict(**key,t=t,kind="overlap",pair=j,
                        **dict(zip(METRICS,vals))))
    finally:
        hook.remove()
    assert calls==count*16*(horizon//20)
    values=pd.DataFrame(records).assign(seed=seed,arm=arm,weight_sha256=meta["sha256"])
    print("phase",seed,arm,count,calls,len(values),flush=True)
    return values,dict(seed=seed,arm=arm,checkpoint="last" if last else "selected",quartets=count,
                       horizon=horizon,calls=calls,weight_sha256=meta["sha256"])


def summarize_phase(rows,suffix="phase"):
    result=[]
    contrasts=[]
    for (seed,arm,kind),data in rows.groupby(["seed","arm","kind"]):
        for lo,hi in ((1,20),(21,200),(161,200)):
            z=data[(data.t>=lo-1)&(data.t<hi)]
            agg=aggregate(z,list(METRICS))
            for re,s in [("equal_Re",agg.mean()),*agg.iterrows()]:
                normal=(s.correction_energy*s.native_mse)**.5
                result.append(dict(seed=seed,arm=arm,kind=kind,lo=lo,hi=hi,condition=re,
                                   gain_over_native_pct=100*(1-s.mse/s.native_mse),
                                   correction_cosine=s.compensation/normal if normal>0 else 0.,**s.to_dict()))
    for kind,table in rows.groupby("kind"):
        for lo,hi in ((1,20),(21,200),(161,200)):
            period=table[(table.t>=lo-1)&(table.t<hi)]
            for seed in [*sorted(period.seed.unique()),"combined"]:
                selected=period if seed=="combined" else period[period.seed.eq(seed)]
                levels=selected.groupby(["condition","file","arm"])[["mse","native_mse","wave_mse"]].mean()
                vals=levels.mse.unstack("arm")
                for name in ("far","field","simple"):
                    comp=vals.assign(a=-vals.near,b=-vals[name],field_energy=vals[name])
                    stats=gain_difference(comp,"a","b")
                    m=levels.xs(name,level="arm").groupby(level=0).mean().mean()
                    p=levels.xs("near",level="arm").groupby(level=0).mean().mean()
                    contrasts.append(dict(seed=seed,kind=kind,lo=lo,hi=hi,control=name,
                                          wave_pp=100*(m.wave_mse-p.wave_mse)/m.mse,**stats))
    table=pd.DataFrame(contrasts)
    table.to_csv(R/f"{TAG}_{suffix}_paired.csv",index=False)
    pd.DataFrame(result).to_csv(R/f"{TAG}_{suffix}_summary.csv",index=False)
    print(table.query('seed=="combined" and lo==21 and hi==200').round(5).to_string(index=False),flush=True)


@torch.inference_mode()
def fit_probe(native,source,seed,arm,plan,last=False):
    head,meta=model_for(native,seed,arm,last)
    checkpoint="last" if last else "selected"
    labels=[]
    counts=0
    rows=[]
    def monitor(_,args):
        nonlocal counts
        if not labels:
            assert args[0].count_nonzero()==0
        labels.append(int(args[1][0]))
        counts+=len(args[0])
    hook=native.net.net.register_forward_pre_hook(monitor)
    try:
        for k,(batch,burn) in enumerate(plan):
            seq=source.load(batch,20*(burn+LEADS))
            h=seq[:,:,:20].contiguous()
            ctx=head.prepare(h)
            for j in range(burn+LEADS):
                labels.clear()
                h,_=release(head,native,ctx,h,20*j)
                assert labels==[99,66,33,0]
                if j>=burn:
                    e=h-seq[:,:,20*(j+1):20*(j+2)]
                    rows.append(dict(seed=seed,arm=arm,checkpoint=checkpoint,batch=k,t=20*j,file=batch[0]["file"],condition=batch[0]["re"],
                                     field=float((e/ctx[1]).square().mean()),
                                     near=float(differences(e,ctx[1],"near").square().mean()),
                                     far=float(differences(e,ctx[1],"far").square().mean())))
    finally:
        hook.remove()
    assert counts==sum(4*len(rows)*(burn+LEADS) for rows,burn in plan)
    return rows,dict(seed=seed,arm=arm,checkpoint=checkpoint,role="fit",batches=len(plan),calls=counts,weight_sha256=meta["sha256"])


def source_fit(native,seeds):
    source=Episodes("dipred","fit")
    out,info=[],[]
    for seed in seeds:
        plan=origins(source,seed)[:CALIBRATION_BATCHES]
        for arm in ("parent",*ARMS):
            _,meta=model_for(native,seed,arm)
            choices=(False,True) if arm in LEARNERS and meta["selected"]!=meta["steps"] else (False,)
            for last in choices:
                values,budget=fit_probe(native,source,seed,arm,plan,last)
                out.extend(values)
                info.append(budget)
    scores=pd.DataFrame(out)
    scores.to_csv(R/f"{TAG}_source_fit_files.csv",index=False)
    by_arm=scores.groupby(["seed","arm","checkpoint"])[["field","near","far"]].mean().reset_index()
    by_arm.to_csv(R/f"{TAG}_source_fit.csv",index=False)
    (R/f"{TAG}_source_fit_budget.json").write_text(json.dumps(info,indent=2)+"\n")
    print(by_arm.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("score","summary","phase","phase-fixed","runtime"))
    p.add_argument("--seeds",type=int,nargs="+",default=(42,))
    a=p.parse_args()
    if a.task=="summary":
        summarize(a.seeds,TAG,LEARNERS,model_for)
        raise SystemExit
    native=Native()
    dev=Episodes("dipred","dev")
    if a.task in ("phase","phase-fixed"):
        fixed=a.task=="phase-fixed"
        suffix="phase_fixed" if fixed else "phase"
        rows,meta=[],[]
        for seed in a.seeds:
            for arm in ARMS:
                d,b=phase(native,dev,seed,arm,fixed)
                rows.append(d)
                meta.append(b)
        d=pd.concat(rows,ignore_index=True)
        d.to_csv(R/f"{TAG}_{suffix}_files.csv.gz",index=False)
        (R/f"{TAG}_{suffix}_budget.json").write_text(json.dumps(meta,indent=2)+"\n")
        summarize_phase(d,suffix)
        if not fixed:
            del dev
            source_fit(native,a.seeds)
    else:
        for seed in a.seeds:
            {"score":score,"runtime":runtime}[a.task](native,dev,seed,TAG,LEARNERS,model_for)
