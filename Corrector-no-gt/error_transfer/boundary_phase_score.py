"""Measure ordinary rollouts and same-valid-time increments across window layouts."""
import argparse
import json

import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .boundary_phase_training import (EARLY, LATE, MODES, R, TAG, assert_physics, edge_samples, increments,
                                      model_for)
from .conditional_window_score import rollout_rows
from .data import Episodes
from .history_perturbation_score import aggregate, outpath, runtime, score, summarize
from .local_pulse_credit import FRAMES, Trajectory
from .matched_full_score import KEYS
from .multiscale_residual_score import NativeOnly
from .origin_pair_training import CALIBRATION_BATCHES, FAR, NEAR, origins
from .output_residual_score import save
from .parent_innovation_denoising_score import gain_difference
from .six_window_feedback import LEADS

PHASES=(NEAR,10)
PROBE=(*MODES,"field","parent")
ARMS=(*MODES,"field","simple")
BATCH=4


def natural_groups(native,dev,seeds):
    path=R/f"{TAG}_no_corrector_parts.csv.gz"
    if not path.is_file():
        rows,_=rollout_rows(native,dev,NativeOnly())
        save(rows,path,dict(sha256=sha(CHECKPOINT)))
    no=pd.read_csv(path)
    assert len(no)==144 and no.weight_sha256.eq(sha(CHECKPOINT)).all()
    main,fixed=[],[]
    for seed in seeds:
        nominal=no[KEYS+["mse"]].rename(columns={"mse":"no_corrector"})
        matched={}
        for arm in (*ARMS,"parent"):
            _,initial=model_for(native,seed,arm)
            d=pd.read_csv(outpath(seed,arm,"normal","parts",TAG))
            assert len(d)==144 and d.weight_sha256.eq(initial["sha256"]).all()
            nominal=nominal.merge(d[KEYS+["mse"]].rename(columns={"mse":arm}),on=KEYS,validate="one_to_one")
            if arm=="parent":
                continue
            model,final=model_for(native,seed,arm,True)
            if initial["selected"]!=initial["steps"]:
                path=outpath(seed,arm,"last","parts",TAG)
                if not path.is_file():
                    val,_=rollout_rows(native,dev,model)
                    save(val,path,final)
                d=pd.read_csv(path)
                assert len(d)==144 and d.weight_sha256.eq(final["sha256"]).all()
            matched[arm]=d.groupby(["condition","file","lo","hi"]).mse.mean()
        for (lo,hi),g in nominal.groupby(["lo","hi"]):
            q=aggregate(g,["no_corrector",*ARMS,"parent"])
            for c,v in [("equal_Re",q.mean()),*q.iterrows()]:
                main.append(dict(seed=seed,lo=lo,hi=hi,condition=c,**v.to_dict()))
        for (lo,hi),v in pd.DataFrame(matched).groupby(level=["lo","hi"]):
            for arm in MODES:
                for c in set(ARMS)-{arm}:
                    t=(-v).assign(field_energy=v[c])
                    fixed.append(dict(seed=seed,lo=lo,hi=hi,candidate=arm,control=c,**gain_difference(t,arm,c)))
    pd.DataFrame(main).to_csv(R/f"{TAG}_primary.csv",index=False)
    table=pd.DataFrame(fixed).sort_values(["seed","lo","hi","candidate","control"])
    table.to_csv(R/f"{TAG}_fixed_paired.csv",index=False)


def quartet_cases(data,offset,horizon):
    for row in data.rows:
        for origin in (0,400):
            if origin+FAR+offset+FRAMES+horizon<=row["frames"]:
                yield [dict(row,start=origin+start) for start in (0,offset,FAR,FAR+offset)]


def compare(old,new,units,offset):
    old_pred,old_raw,old_truth=old
    pred,raw,truth=new
    assert_physics(old_truth,truth,offset)
    old_error,new_error=old_pred-old_truth,pred-truth
    cut,inside=increments(old_error,new_error,torch.ones_like(units),offset)
    cut_raw,inside_raw=increments(old_raw-old_truth,raw-truth,torch.ones_like(units),offset)
    cut_scaled,inside_scaled=increments(old_error,new_error,units,offset)
    true_cut,_=increments(old_truth,truth,torch.ones_like(units),offset)
    axes=(2,3,4,5)
    parent,prompt,_,_=edge_samples(old_error,new_error,offset)
    values=dict(cut_mse=cut.square().mean(axes),inside_mse=inside.square().mean(axes),
                common_increment=.25*(cut+inside).square().mean(axes),
                agreement=.25*(cut-inside).square().mean(axes),reverse_agreement=.25*(cut-inside.flip(3)).square().mean(axes),
                disagreement_scaled=.25*(cut_scaled-inside_scaled).square().mean(axes),
                native_cut_mse=cut_raw.square().mean(axes),native_inside_mse=inside_raw.square().mean(axes),
                increment_energy=true_cut.square().mean(axes),
                first_frames_mse=prompt.square().mean(axes),last_frames_mse=parent.square().mean(axes))
    return values


@torch.inference_mode()
def phase_probe(native,data,seed,arm,role,offset):
    head,info=model_for(native,seed,arm,True)
    if role=="fit":
        assert offset==NEAR
        batches=[(i,rows,burn,FRAMES*(burn+LEADS)) for i,(rows,burn) in enumerate(origins(data,seed)[:CALIBRATION_BATCHES])]
    else:
        batches=[(i,rows,0,200) for i,rows in enumerate(quartet_cases(data,offset,200))]
    output=[]
    with Trajectory(native) as run:
        for i,rows,burn,horizon in batches:
            seq=data.load(rows,horizon)
            h=seq[:,:,:FRAMES].contiguous()
            context=head.prepare(h)
            previous=None
            files=[dict(file=rows[a]["file"],condition=rows[a]["re"],origin=rows[a]["start"],
                        shifted_origin=rows[b]["start"],quartet=i) for a,b in zip(EARLY,LATE)]
            for j in range(horizon//FRAMES):
                pred,raw=run.issue(head,context,h,FRAMES*j)
                truth=seq[:,:,FRAMES*(j+1):FRAMES*(j+2)]
                pair=(pred,raw,truth)
                if j>burn:
                    values=compare(previous,pair,context[1],offset)
                    keys=list(values)
                    group=torch.stack([values[k] for k in keys],dim=-1).tolist()
                    for case,both in zip(files,group):
                        for side,stats in zip(("early","late"),both):
                            output.append(dict(**case,seed=seed,role=role,offset=offset,arm=arm,
                                               t=FRAMES*j,side=side,**dict(zip(keys,stats))))
                if j>=burn:
                    previous=pair
                h=pred
        budget=sum(4*len(rows)*(horizon//FRAMES) for _,rows,_,horizon in batches)
        assert run.calls==budget
    return output,dict(seed=seed,role=role,arm=arm,offset=offset,calls=budget,
                       groups=len(batches),checkpoint=info["sha256"],physics_checks=len(output)//4)


def summarize_phase(data):
    paired,summary=[],[]
    metrics=("cut_mse","inside_mse","common_increment","agreement","reverse_agreement","disagreement_scaled",
             "native_cut_mse","native_inside_mse","increment_energy","first_frames_mse","last_frames_mse")
    for (seed,role,offset),chunk in data.groupby(["seed","role","offset"]):
        for arm,d in chunk.groupby("arm"):
            by_re=aggregate(d,list(metrics))
            for c,v in [("equal_Re",by_re.mean()),*by_re.iterrows()]:
                summary.append(dict(seed=seed,role=role,offset=offset,arm=arm,condition=c,
                                    phase_share_pct=100*v.agreement/(v.agreement+v.common_increment),**v.to_dict()))
        for metric in metrics:
            wide=chunk.groupby(["condition","file","arm"])[metric].mean().unstack("arm")
            for c in sorted(set(wide)-{"aligned"}):
                q=(-wide).assign(field_energy=wide[c])
                paired.append(dict(seed=seed,role=role,offset=offset,metric=metric,
                                   candidate="aligned",control=c,**gain_difference(q,"aligned",c)))
    table=pd.DataFrame(paired)
    table.to_csv(R/f"{TAG}_phase_paired.csv",index=False)
    pd.DataFrame(summary).to_csv(R/f"{TAG}_phase_summary.csv",index=False)
    print(table.query('role=="dev" and metric in ["cut_mse","agreement"]').round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("score","summary","probe","runtime"))
    p.add_argument("--seeds",type=int,nargs="+",default=(42,))
    a=p.parse_args()
    if a.task=="summary":
        summarize(a.seeds,TAG,MODES,model_for)
        raise SystemExit
    native=Native()
    dev=Episodes("dipred","dev")
    if a.task=="score":
        for seed in a.seeds:
            score(native,dev,seed,TAG,MODES,model_for)
        natural_groups(native,dev,a.seeds)
    elif a.task=="runtime":
        for seed in a.seeds:
            runtime(native,dev,seed,TAG,MODES,model_for)
    else:
        fit=Episodes("dipred","fit")
        rows,budget=[],[]
        for seed in a.seeds:
            for arm in PROBE:
                for role,data,offsets in (("fit",fit,(NEAR,)),("dev",dev,PHASES)):
                    for offset in offsets:
                        m,b=phase_probe(native,data,seed,arm,role,offset)
                        rows.extend(m)
                        budget.append(b)
        table=pd.DataFrame(rows)
        table.to_csv(R/f"{TAG}_phase_files.csv.gz",index=False)
        (R/f"{TAG}_phase_budget.json").write_text(json.dumps(budget,indent=2)+"\n")
        summarize_phase(table)
