"""Measure aligned previews under matched and independent rollout histories."""
import argparse
import json

import pandas as pd
import torch

from flow import Native
from .conditional_window_score import BATCH
from .data import Episodes, groups
from .delayed_history_score import controls
from .history_perturbation_score import runtime, score, summarize
from .learned_forecast_revision import ARMS, BLOCK, FRAMES, LEARNERS, R, TAG, groups_of_five, half_grid, model_for
from .local_pulse_credit import Trajectory
from .parent_innovation_denoising_score import gain_difference
from .transport_split_score import METRICS, PULSES, measurements

MODES = (*ARMS, "no_branch")
AXES = (1, 2, 3, 4)
LEADS = tuple(range(1, FRAMES//BLOCK + 1))
LEAD_METRICS = tuple(f"{arm}_mse_block{i}" for arm in ("preview", "persistence") for i in LEADS)
DIAGNOSTICS = ("preview_mse","persistence_mse","preview_within_mse","persistence_within_mse",
               "revision_wave_cosine","revision_wave_rms","preview_wave_cosine","no_preview_wave_cosine",
               "preview_wave_rms","no_preview_wave_rms",*LEAD_METRICS)


def comparison(ctx, past, persistence, raw, y):
    center, unit = ctx.core[:2]
    target = groups_of_five(half_grid((y-center)/unit))
    baseline = groups_of_five(half_grid((raw-center)/unit))
    innovation = (past-baseline)*unit
    residual = (target-baseline)*unit
    wave = innovation-innovation.mean(2,keepdim=True)
    true_wave = residual-residual.mean(2,keepdim=True)
    old_wave = (past-past.mean(2,keepdim=True))*unit
    raw_only = wave-old_wave
    true_power = true_wave.square().mean(AXES)

    def angle(direction):
        power = direction.square().mean(AXES)
        return (direction*true_wave).mean(AXES) / (power*true_power).clamp_min(1.e-30).sqrt()
    p = (past-target)*unit
    q = (persistence-target)*unit
    full = torch.stack((p.square().mean(AXES),q.square().mean(AXES),
                        (p-p.mean(2,keepdim=True)).square().mean(AXES),
                        (q-q.mean(2,keepdim=True)).square().mean(AXES),
                        angle(wave), wave.square().mean(AXES).sqrt(),
                        angle(old_wave), angle(raw_only),
                        old_wave.square().mean(AXES).sqrt(), raw_only.square().mean(AXES).sqrt()),1)
    blocks = torch.cat((p.square().mean((1,3,4)), q.square().mean((1,3,4))),1)
    return torch.cat((full,blocks),1).tolist()


@torch.inference_mode()
def intervention(native, dev, seed):
    model, ck = model_for(native, seed, "ordered", last=True)
    cases = dev.cases(200,"dev")
    records, diagnostics = [], []
    with Trajectory(native) as trace:
        for batch in groups(cases,BATCH):
            seq = dev.load(batch,200)
            prefix = seq[:,:,:FRAMES].contiguous()
            h = prefix
            ctx = model.prepare(h)
            repeated = model.prepare(prefix.repeat(len(MODES),1,1,1,1))
            keys = [dict(seed=seed,file=c["file"],condition=c["re"],origin=c["start"]) for c in batch]
            for t in range(0,200,FRAMES):
                previous, persistence = ctx.preview, ctx.reference
                y = seq[:,:,t+FRAMES:t+2*FRAMES]
                if t not in PULSES:
                    h, raw = trace.issue(model,ctx,h,t)
                else:
                    trace.stages.clear()
                    raw,a,b = model.core.issue(native,ctx.core,h,t)
                    assert trace.stages==[99,66,33,0]
                    fields=model.fields(ctx,h,raw,a,b)
                    active, ref = model.issue_preview(fields)
                    changes=[model.revise(ctx,fields,active,previous,arm) for arm in ARMS]
                    changes.append(torch.zeros_like(raw))
                    predictions=[(raw+a+(b+d)).contiguous() for d in changes]
                    ctx.preview,ctx.reference=active,ref
                    repeated.preview=active.repeat(len(MODES),1,1,1,1)
                    repeated.reference=ref.repeat(len(MODES),1,1,1,1)
                    nxt,_=trace.issue(model,repeated,torch.cat(predictions).contiguous(),t+FRAMES)
                    next_y=seq[:,:,t+2*FRAMES:t+3*FRAMES]
                    for scope,preds,tgt in (("current",predictions,y),("next",nxt.split(len(batch)),next_y)):
                        for arm,p in zip(MODES,preds):
                            for key,values in zip(keys,measurements(p,tgt).tolist()):
                                records.append(dict(**key,t=t,scope=scope,arm=arm,**dict(zip(METRICS,values))))
                    h=predictions[0]
                if previous is not None:
                    for key,values in zip(keys,comparison(ctx,previous,persistence,raw,y)):
                        diagnostics.append(dict(**key,t=t,**dict(zip(DIAGNOSTICS,values))))
        samples = len(cases)*4*(200//FRAMES + len(PULSES)*len(MODES))
        assert trace.calls==samples
    preview = pd.DataFrame(diagnostics)
    preview.to_csv(R/f"{TAG}_{seed}_preview_skill.csv.gz",index=False)
    losses = pd.DataFrame(records)
    losses.to_csv(R/f"{TAG}_{seed}_probe_files.csv.gz",index=False)
    reports=[]
    for (scope,window), part in pd.concat((losses.assign(window="all"),losses.assign(window=losses.t.astype(str)))).groupby(["scope","window"]):
        for metric in METRICS:
            scores=part.groupby(["condition","file","arm"])[metric].mean().unstack("arm")
            for control in MODES[1:]:
                q=(-scores).assign(field_energy=scores[control])
                reports.append(dict(seed=seed,scope=scope,window=window,metric=metric,control=control,
                                    **gain_difference(q,"ordered",control)))
    pairs = pd.DataFrame(reports)
    pairs.to_csv(R/f"{TAG}_{seed}_probe_paired.csv",index=False)
    book = dict(seed=seed, actual_denoiser_calls=samples, cases=len(cases), modes=MODES, pulse=PULSES,
                checkpoint=ck["sha256"], step=ck["selected"])
    (R/f"{TAG}_{seed}_probe_budget.json").write_text(json.dumps(book,indent=2)+"\n")
    summary=[]
    for t, period in pd.concat((preview.assign(window="all"),preview.assign(window=preview.t.astype(str)))).groupby("window"):
        scores=period.groupby(["condition","file"])[list(DIAGNOSTICS)].mean().groupby(level=0).mean()
        for condition,values in [("equal_Re",scores.mean()),*scores.iterrows()]:
            more={f"gain_block{i}_pct":100*(1-values[f"preview_mse_block{i}"]/values[f"persistence_mse_block{i}"])
                  for i in LEADS}
            summary.append(dict(seed=seed,window=t,condition=condition,**values.to_dict(),**more,
                                full_gain_pct=100*(1-values.preview_mse/values.persistence_mse),
                                within_gain_pct=100*(1-values.preview_within_mse/values.persistence_within_mse)))
    info=pd.DataFrame(summary)
    info.to_csv(R/f"{TAG}_{seed}_preview_summary.csv",index=False)
    columns=("window","full_gain_pct","within_gain_pct","revision_wave_cosine","preview_wave_cosine",
             "no_preview_wave_cosine",
             *(f"gain_block{i}_pct" for i in LEADS))
    print(info.query('condition=="equal_Re"')[list(columns)].round(6).to_string(index=False),flush=True)
    print(pairs.query('window=="all"').round(6).to_string(index=False),flush=True)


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
            intervention(native,dev,seed)
    if args.task in ("all","runtime"):
        for seed in args.seeds:
            runtime(native,dev,seed,TAG,LEARNERS,model_for)
