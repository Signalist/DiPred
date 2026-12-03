"""Evaluate learned output retiming and same-history physical interventions."""
import argparse
import json

import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .conditional_window_score import BATCH, rollout_rows
from .data import Episodes, groups
from .history_perturbation_score import aggregate, outpath, runtime, score, summarize
from .local_pulse_credit import Trajectory
from .monotone_time_warp import FRAMES, optimize, render
from .output_residual_score import save
from .output_time_registration import ARMS, LEARNERS, R, TAG, alter, model_for
from .parent_innovation_denoising_score import gain_difference
from .transport_split_score import METRICS, PULSES, measurements

KEYS = ["condition","file","origin","lo","hi"]
AXES = (1,2,3,4)
MODES = ("ordered","zero","moment_preserving","symmetric","opposite","tangent","same_rms_fitted")


def fixed_scores(native,dev,seeds):
    naked = pd.read_csv(R/"boundary_phase_training_no_corrector_parts.csv.gz")
    assert len(naked)==144 and naked.weight_sha256.eq(sha(CHECKPOINT)).all()
    assert naked.batch_size.eq(BATCH).all()
    naked.to_csv(R/f"{TAG}_no_corrector_parts.csv.gz",index=False)
    rows, paired = [], []
    for seed in seeds:
        joint=naked[KEYS+["mse"]].rename(columns={"mse":"no_corrector"})
        for arm in (*ARMS,"simple","parent"):
            model, meta = model_for(native,seed,arm,last=True)
            original=outpath(seed,arm,"normal","parts",TAG)
            output=pd.read_csv(original)
            if not output.weight_sha256.eq(meta["sha256"]).all():
                target=outpath(seed,arm,"last","parts",TAG)
                if not target.exists():
                    parts,_=rollout_rows(native,dev,model)
                    save(parts,target,meta)
                output=pd.read_csv(target)
            assert len(output)==144 and output.weight_sha256.eq(meta["sha256"]).all()
            joint=joint.merge(output[KEYS+["mse"]].rename(columns={"mse":arm}),on=KEYS,validate="one_to_one")
        for (lo,hi),x in joint.groupby(["lo","hi"]):
            names=["no_corrector",*ARMS,"simple","parent"]
            grouped=aggregate(x,names)
            rows.extend(dict(seed=seed,lo=lo,hi=hi,condition=re,**q.to_dict())
                        for re,q in [("equal_Re",grouped.mean()),*grouped.iterrows()])
            y=x.groupby(["condition","file"])[names].mean()
            for ctl in ("no_corrector","tangent","smooth","field","simple","parent"):
                q=(-y).assign(field_energy=y[ctl])
                paired.append(dict(seed=seed,lo=lo,hi=hi,arm="ordered",control=ctl,**gain_difference(q,"ordered",ctl)))
    result=pd.DataFrame(paired)
    result.to_csv(R/f"{TAG}_fixed_paired.csv",index=False)
    pd.DataFrame(rows).to_csv(R/f"{TAG}_primary.csv",index=False)
    print(result.query("lo==21 and hi==200").round(6).to_string(index=False),flush=True)


@torch.no_grad()
def probe(native,dev,seed):
    model,ck=model_for(native,seed,"ordered",last=True)
    episodes=dev.cases(200,"dev")
    rows,fields=[],[]
    with Trajectory(native) as trace:
        for batch in groups(episodes,BATCH):
            seq=dev.load(batch,200)
            h=seq[:,:,:FRAMES].contiguous()
            ctx=model.prepare(h)
            fork=model.prepare(h.repeat(len(MODES),1,1,1,1))
            keys=[dict(file=c["file"],condition=c["re"],origin=c["start"],seed=seed) for c in batch]
            for t in range(0,200,FRAMES):
                if t not in PULSES:
                    h,_=trace.issue(model,ctx,h,t)
                    continue
                trace.stages.clear()
                raw,a,b=model.core.issue(native,ctx[0],h,t)
                assert trace.stages==[99,66,33,0]
                digital,shift=model.fields(ctx,h,raw,a,b)
                base=(raw+a+digital).contiguous()
                y=seq[:,:,t+FRAMES:t+2*FRAMES]
                later=seq[:,:,t+2*FRAMES:t+3*FRAMES]
                _, f = optimize(base,y,ctx[0][1])
                fitted = f["warp"]
                drift = shift.square().mean(AXES).sqrt()
                fitted_rms = fitted.square().mean(AXES).sqrt()
                norm_ratio=(drift/fitted_rms.clamp_min(1.e-12)).clamp(max=1.)
                same_dose=fitted*norm_ratio[:,None,None,None,None]
                warped=[alter(base,shift,"ordered"),base,render(base,shift,"moment_preserving"),
                        render(base,shift,"smooth"),render(base,-shift,"warp"),alter(base,shift,"tangent"),
                        render(base,same_dose,"warp")]
                variants=[(raw+a+(digital+(value-base))).contiguous() for value in warped]
                nxt,_=trace.issue(model,fork,torch.cat(variants).contiguous(),t+FRAMES)
                effect = (variants[0]-base).square().mean(AXES).sqrt()
                cosine=(shift*fitted).mean(AXES)/(drift*fitted_rms).clamp_min(1.e-15)
                stats=torch.stack((drift,effect,fitted_rms,cosine,norm_ratio),1)
                for key,v in zip(keys,stats.tolist()):
                    labels=("shift_rms","phase_change_rms","fitted_shift_rms","fitted_direction_cosine",
                            "fit_scale_to_same_dose")
                    fields.append(dict(**key,t=t,**dict(zip(labels,v))))
                for scope,predictions,target in (("current",variants,y),("next",nxt.split(len(batch)),later)):
                    for arm,p in zip(MODES,predictions):
                        for key,v in zip(keys,measurements(p,target).tolist()):
                            rows.append(dict(**key,t=t,scope=scope,mode=arm,**dict(zip(METRICS,v))))
                h=variants[0]
        count=len(episodes)*4*(200//FRAMES+len(PULSES)*len(MODES))
        assert trace.calls==count
    report=pd.DataFrame(rows)
    report.to_csv(R/f"{TAG}_{seed}_probe_files.csv.gz",index=False)
    pd.DataFrame(fields).to_csv(R/f"{TAG}_{seed}_probe_geometry.csv",index=False)
    (R/f"{TAG}_{seed}_probe_budget.json").write_text(json.dumps(dict(
        seed=seed,modes=MODES,pulses=PULSES,sample_denoiser_calls=count,checkpoint=ck["sha256"],step=ck["selected"]),indent=2)+"\n")
    summary=[]
    for (scope,window),x in pd.concat((report.assign(window="all"),report.assign(window=report.t.astype(str)))).groupby(["scope","window"]):
        for metric in METRICS:
            z=x.groupby(["condition","file","mode"])[metric].mean().unstack("mode")
            for c in MODES[1:]:
                v=(-z).assign(field_energy=z[c])
                summary.append(dict(seed=seed,scope=scope,window=window,metric=metric,arm="ordered",control=c,
                                    **gain_difference(v,"ordered",c)))
    data=pd.DataFrame(summary)
    data.to_csv(R/f"{TAG}_{seed}_probe_paired.csv",index=False)
    print(data.query('window=="all"').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("all","score","summary","probe","runtime"))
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
