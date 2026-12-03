"""Score direct phase labels, equal-amplitude interventions, and autonomous rollouts."""
import argparse
import json

import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .conditional_window_score import BATCH, rollout_rows
from .data import Episodes, groups
from .history_perturbation_score import aggregate, outpath, runtime, score, summarize
from .local_pulse_credit import Trajectory
from .output_residual_score import save
from .parent_innovation_denoising_score import gain_difference
from .phase_residual_supervision import (ARMS, FRAMES, LEARNERS, R, TAG, decomposition, expand, model_for,
                                        tile_average)
from .transport_split_score import METRICS, PULSES, measurements

KEYS=("condition","file","origin","lo","hi")
MODES=("ordered","zero","opposite","label_same_rms","label_full")
SKILLS=("coefficient_mse","zero_coefficient_mse","direction_cosine",
        "predicted_direction_rms","label_direction_rms")
AXES=(1,2,3,4)


def fixed_scores(native,dev,seeds):
    naked=pd.read_csv(R/"boundary_phase_training_no_corrector_parts.csv.gz")
    assert len(naked)==144 and naked.weight_sha256.eq(sha(CHECKPOINT)).all() and naked.batch_size.eq(BATCH).all()
    naked.to_csv(R/f"{TAG}_no_corrector_parts.csv.gz",index=False)
    rows,paired=[],[]
    for seed in seeds:
        joint=naked[list(KEYS)+["mse"]].rename(columns={"mse":"no_corrector"})
        for arm in (*ARMS,"simple","parent"):
            net,meta=model_for(native,seed,arm,last=True)
            table=pd.read_csv(outpath(seed,arm,"normal","parts",TAG))
            if not table.weight_sha256.eq(meta["sha256"]).all():
                final=outpath(seed,arm,"last","parts",TAG)
                if not final.exists():
                    parts,_=rollout_rows(native,dev,net)
                    save(parts,final,meta)
                table=pd.read_csv(final)
            assert len(table)==144 and table.weight_sha256.eq(meta["sha256"]).all() and table.batch_size.eq(BATCH).all()
            joint=joint.merge(table[list(KEYS)+["mse"]].rename(columns={"mse":arm}),on=list(KEYS),validate="one_to_one")
        for (lo,hi),tab in joint.groupby(["lo","hi"]):
            names=["no_corrector",*ARMS,"simple","parent"]
            by_re=aggregate(tab,names)
            rows.extend(dict(seed=seed,lo=lo,hi=hi,condition=re,**v.to_dict())
                        for re,v in [("equal_Re",by_re.mean()),*by_re.iterrows()])
            grouped=tab.groupby(["condition","file"])[names].mean()
            for control in ("no_corrector","plain","field","shuffled","simple","parent"):
                z=(-grouped).assign(field_energy=grouped[control])
                paired.append(dict(seed=seed,lo=lo,hi=hi,arm="ordered",control=control,
                                   **gain_difference(z,"ordered",control)))
    result=pd.DataFrame(paired)
    result.to_csv(R/f"{TAG}_fixed_paired.csv",index=False)
    pd.DataFrame(rows).to_csv(R/f"{TAG}_primary.csv",index=False)
    print(result.query("lo==21 and hi==200").round(6).to_string(index=False),flush=True)


def measures(coef,label,basis,confidence):
    weight=tile_average(basis.square())
    def local_rms(x):
        return (weight*x.square()).mean(AXES).sqrt()
    learned,true=local_rms(coef),local_rms(label)
    dot=(weight*coef*label).mean(AXES)
    sd=(dot/(learned*true).clamp_min(1.e-18))
    return torch.stack((((coef-label).square()*confidence).mean(AXES),
                        (label.square()*confidence).mean(AXES),sd,learned,true),1)


@torch.inference_mode()
def skill(native,seed):
    scores,budget=[],[]
    for role in ("fit","dev"):
        ds=Episodes("dipred",role)
        all_cases=ds.cases(200,role,seed)
        if role=="fit":
            cases=list({row["file"]:row for row in reversed(all_cases)}.values())
        else:
            cases=all_cases
        for arm in ("ordered","plain"):
            model,meta=model_for(native,seed,arm,last=True)
            with Trajectory(native) as trace:
                for batch in groups(cases,BATCH):
                    seq=ds.load(batch,200)
                    init=seq[:,:,:FRAMES].contiguous()
                    ctx=model.prepare(init)
                    center,unit=ctx[0][:2]
                    h=init
                    keys=[dict(seed=seed,file=c["file"],condition=c["re"],origin=c["start"]) for c in batch]
                    for t in range(0,200,FRAMES):
                        trace.stages.clear()
                        raw,a,b,(base,_,coef,basis)=model.issue_components(native,ctx,h,t)
                        assert trace.stages==[99,66,33,0]
                        h=(raw+a+b).contiguous()
                        real=(seq[:,:,t+FRAMES:t+2*FRAMES]-center)/unit
                        label,_,conf=decomposition(real-base,basis)
                        for key,items in zip(keys,measures(coef,label,basis,conf).tolist()):
                            scores.append(dict(**key,role=role,arm=arm,t=t,**dict(zip(SKILLS,items))))
                assert trace.calls==len(cases)*40
            budget.append(dict(seed=seed,role=role,arm=arm,cases=len(cases),sample_denoiser_calls=trace.calls,
                               sha256=meta["sha256"]))
    frame=pd.DataFrame(scores)
    frame.to_csv(R/f"{TAG}_{seed}_skills.csv.gz",index=False)
    pd.DataFrame(budget).to_csv(R/f"{TAG}_{seed}_skills_budget.csv",index=False)
    x=frame[frame.t.ge(20)].groupby(["role","arm","condition","file"])[list(SKILLS)].mean().groupby(level=[0,1,2]).mean()
    more=x.groupby(level=[0,1]).mean()
    more["relative_label_gain_pct"]=100*(1-more.coefficient_mse/more.zero_coefficient_mse)
    more.to_csv(R/f"{TAG}_{seed}_skills_equal_re.csv")
    x.to_csv(R/f"{TAG}_{seed}_skills_by_re.csv")
    print(more.round(6).to_string(),flush=True)


@torch.inference_mode()
def probe(native,dev,seed):
    model,meta=model_for(native,seed,"ordered",last=True)
    cases=dev.cases(200,"dev")
    rows,geometry=[],[]
    with Trajectory(native) as trace:
        for batch in groups(cases,BATCH):
            seq=dev.load(batch,200)
            prefix=seq[:,:,:FRAMES].contiguous()
            h=prefix
            ctx=model.prepare(prefix)
            fork=model.prepare(prefix.repeat(len(MODES),1,1,1,1))
            center,unit=ctx[0][:2]
            keys=[dict(seed=seed,file=c["file"],condition=c["re"],origin=c["start"]) for c in batch]
            for t in range(0,200,FRAMES):
                if t not in PULSES:
                    h,_=trace.issue(model,ctx,h,t)
                    continue
                trace.stages.clear()
                raw,a,b=model.core.issue(native,ctx[0],h,t)
                assert trace.stages==[99,66,33,0]
                base,num,coef,basis=model.parts(ctx,h,raw,a,b)
                actual=seq[:,:,t+FRAMES:t+2*FRAMES]
                later=seq[:,:,t+2*FRAMES:t+3*FRAMES]
                oracle,_,conf=decomposition((actual-center)/unit-base,basis)
                signal=measures(coef,oracle,basis,conf)
                ratio=(signal[:,3]/signal[:,4].clamp_min(1.e-12)).clamp(max=1.)
                fitted_same=oracle*ratio[:,None,None,None,None]
                directions=(coef,torch.zeros_like(coef),-coef,fitted_same,oracle)
                outputs=[(raw+a+(b+(num+expand(z)*basis)*unit)).contiguous() for z in directions]
                subsequent,_=trace.issue(model,fork,torch.cat(outputs).contiguous(),t+FRAMES)
                for key,parts in zip(keys,torch.cat((signal,ratio[:,None]),1).tolist()):
                    geometry.append(dict(**key,t=t,**dict(zip((*SKILLS,"matched_label_scale"),parts))))
                for scope,releases,real in (("current",outputs,actual),("next",subsequent.split(len(batch)),later)):
                    for mode,out in zip(MODES,releases):
                        for key,values in zip(keys,measurements(out,real).tolist()):
                            rows.append(dict(**key,t=t,scope=scope,mode=mode,**dict(zip(METRICS,values))))
                h=outputs[0]
        expected=len(cases)*4*(200//FRAMES+len(PULSES)*len(MODES))
        assert trace.calls==expected
    scores=pd.DataFrame(rows)
    scores.to_csv(R/f"{TAG}_{seed}_probe_files.csv.gz",index=False)
    pd.DataFrame(geometry).to_csv(R/f"{TAG}_{seed}_probe_geometry.csv",index=False)
    (R/f"{TAG}_{seed}_probe_budget.json").write_text(json.dumps(dict(
        seed=seed,mode=MODES,pulses=PULSES,sample_denoiser_calls=expected,checkpoint=meta["sha256"]),indent=2)+"\n")
    rows=[]
    comparisons=[(arm,"zero") for arm in ("ordered","label_same_rms","label_full")]+[
        ("ordered","opposite"),("label_same_rms","ordered")]
    for (scope,window),x in pd.concat((scores.assign(window="all"),scores.assign(window=scores.t.astype(str)))).groupby(["scope","window"]):
        for metric in METRICS:
            y=x.groupby(["condition","file","mode"])[metric].mean().unstack("mode")
            for arm,ref in comparisons:
                q=(-y).assign(field_energy=y[ref])
                rows.append(dict(seed=seed,scope=scope,window=window,metric=metric,arm=arm,control=ref,
                                 **gain_difference(q,arm,ref)))
    out=pd.DataFrame(rows)
    out.to_csv(R/f"{TAG}_{seed}_probe_paired.csv",index=False)
    print(out.query('window=="all"').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("all","score","summary","skill","probe","runtime"))
    p.add_argument("--seeds",nargs="+",type=int,default=(42,))
    args=p.parse_args()
    native,dev=Native(),Episodes("dipred","dev")
    if args.task in ("all","score"):
        for seed in args.seeds:
            score(native,dev,seed,TAG,LEARNERS,model_for)
    if args.task in ("all","summary"):
        summarize(args.seeds,TAG,LEARNERS,model_for)
        fixed_scores(native,dev,args.seeds)
    if args.task in ("all","probe"):
        for seed in args.seeds:
            probe(native,dev,seed)
    if args.task in ("all","runtime"):
        for seed in args.seeds:
            runtime(native,dev,seed,TAG,LEARNERS,model_for)
    if args.task in ("all","skill"):
        for seed in args.seeds:
            skill(native,seed)
