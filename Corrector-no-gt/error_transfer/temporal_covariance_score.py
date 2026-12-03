"""Test changing residual coordinates while retaining the same velocity fields."""
import argparse
import json

import pandas as pd
import torch

from flow import Native
from .conditional_window_score import BATCH
from .data import Episodes, groups
from .delayed_history_score import controls
from .history_perturbation_score import runtime, score, summarize
from .local_pulse_credit import Trajectory
from .temporal_covariance_coordinates import ARMS, FRAMES, LEARNERS, R, TAG, model_for, moment
from .parent_innovation_denoising_score import gain_difference
from .transport_split_score import AXES, METRICS, PULSES, measurements

MODES = (*ARMS,"no_branch")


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
            repeated=model.prepare(prefix.repeat(len(MODES),1,1,1,1))
            unit=ctx[0][1]
            keys=[dict(seed=seed,file=c["file"],condition=c["re"],origin=c["start"]) for c in batch]
            for t in range(0,200,FRAMES):
                if t not in PULSES:
                    h,_=trace.issue(model,ctx,h,t)
                    continue
                trace.stages.clear()
                raw,a,b=model.core.issue(native,ctx[0],h,t)
                assert trace.stages==[99,66,33,0]
                fields = model.fields(ctx, h, raw, a, b)
                covariance = moment(raw, h, unit)
                corrections = [model.decode(ctx, fields, covariance, arm) for arm in ARMS]
                corrections.append(torch.zeros_like(raw))
                releases = [(raw + a + (b + d)).contiguous() for d in corrections]
                nxt, _ = trace.issue(model, repeated, torch.cat(releases).contiguous(), t + FRAMES)
                x, xy, y = covariance.unbind(1)
                anisotropy = ((x-y).square() + 4 * xy.square()).sqrt()
                eig_ratio = (2+x+y+anisotropy) / (2+x+y-anisotropy).clamp_min(2.)
                local_vs_window = (covariance - covariance.mean(2, keepdim=True)).square().mean(AXES).sqrt()
                ordered_branch = corrections[0]
                summary = torch.stack((
                    eig_ratio.mean((1, 2, 3)), local_vs_window,
                    ordered_branch.square().mean(AXES),
                    (ordered_branch - ordered_branch.mean(2, keepdim=True)).square().mean(AXES),
                ), 1)
                for key, outcome in zip(keys, summary.tolist()):
                    geometry.append(dict(**key, t=t, **dict(zip((
                        "metric_eigenvalue_ratio", "metric_deviation_from_window_rms", "branch_msq", "branch_wave_msq",
                    ), outcome))))
                y=seq[:,:,t+FRAMES:t+2*FRAMES]
                z=seq[:,:,t+2*FRAMES:t+3*FRAMES]
                for scope,pack,target in (("current",releases,y),("next",nxt.split(len(batch)),z)):
                    for arm,p in zip(MODES,pack):
                        err=measurements(p,target)
                        shift=(p-pack[0]).square().mean(AXES)
                        q=torch.cat((err,shift[:,None]),1)
                        for key,out in zip(keys,q.cpu().tolist()):
                            rows.append(dict(**key,t=t,scope=scope,mode=arm,**dict(zip((*METRICS,"change_msq"),out))))
                h=releases[0]
        expected=len(cases)*4*(200//FRAMES+len(PULSES)*len(MODES))
        assert trace.calls==expected
    frame=pd.DataFrame(rows)
    frame.to_csv(R/f"{TAG}_{seed}_probe_files.csv.gz",index=False)
    pd.DataFrame(geometry).to_csv(R/f"{TAG}_{seed}_probe_geometry.csv",index=False)
    budget=dict(seed=seed,cases=len(cases),times=PULSES,modes=MODES,step=meta["selected"],checkpoint=meta["sha256"],
                sample_denoiser_calls=expected,deployment_extra_calls=0)
    (R/f"{TAG}_{seed}_probe_budget.json").write_text(json.dumps(budget,indent=2)+"\n")
    sections=pd.concat((frame.assign(window="all"),frame.assign(window=frame.t.astype(str))))
    paired=[]
    for (scope,window),tab in sections.groupby(["scope","window"]):
        for metric in METRICS:
            q=tab.groupby(["condition","file","mode"])[metric].mean().unstack("mode")
            for control in MODES[1:]:
                loss=(-q).assign(field_energy=q[control])
                paired.append(dict(seed=seed,scope=scope,window=window,metric=metric,candidate="ordered",
                                   control=control,**gain_difference(loss,"ordered",control)))
    result=pd.DataFrame(paired)
    result.to_csv(R/f"{TAG}_{seed}_probe_paired.csv",index=False)
    print(result.query('window=="all"').round(6).to_string(index=False),flush=True)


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
        controls(native,dev,args.seeds,tag=TAG,arms=ARMS,loader=model_for)
    if args.task in ("all","probe"):
        for seed in args.seeds:
            probe(native,dev,seed)
    if args.task in ("all","runtime"):
        for seed in args.seeds:
            runtime(native,dev,seed,TAG,LEARNERS,model_for)
