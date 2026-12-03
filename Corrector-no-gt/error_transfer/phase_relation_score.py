"""Measure phase decoding on a single trajectory and its effect on actual releases."""
import argparse
import json

import pandas as pd
import torch
from torch.nn import functional as F

from flow import Native
from .conditional_window_score import BATCH
from .data import Episodes, groups
from .delayed_history_score import controls
from .history_perturbation_score import runtime, score, summarize
from .local_pulse_credit import Trajectory
from .parent_innovation_denoising_score import gain_difference
from .phase_relation_encoder import (ARMS, BLOCK, FRAMES, GAPS, LATENT, LEARNERS, R, TAG, Relation,
                                     model_for, pretrain_path)
from .transport_split_score import AXES, METRICS, PULSES, measurements

MODES=("ordered","sign_swapped","zero_phase","no_branch")


@torch.inference_mode()
def phase_transfer(native,dev,seed):
    classifiers={}
    for arm in ARMS:
        relation=Relation(arm).cuda()
        relation.load_state_dict(torch.load(pretrain_path(seed,arm),map_location="cpu")["model"])
        classifiers[arm]=relation.eval()
    baseline,meta=model_for(native,seed,"parent")
    cases=dev.cases(200,"dev")
    records=[]
    with Trajectory(native) as trace:
        for batch in groups(cases,BATCH):
            v=dev.load(batch,0).contiguous()
            ctx=baseline.prepare(v)
            keys=[dict(seed=seed,file=c["file"],condition=c["re"],origin=c["start"]) for c in batch]
            for t in range(0,200,FRAMES):
                h,raw=trace.issue(baseline,ctx,v,t)
                view=((v[:,:,-BLOCK:],raw[:,:,:BLOCK]),(raw[:,:,:BLOCK],raw[:,:,BLOCK:2*BLOCK]))
                for source,(a,b) in zip(("boundary","within"),view):
                    a,b=F.avg_pool3d(a,(1,2,2)),F.avg_pool3d(b,(1,2,2))
                    for arm,net in classifiers.items():
                        for reversed in (False,True):
                            logits=(net.logits(b,a) if reversed else net.logits(a,b)).argmax(dim=1)
                            expected=len(GAPS) if reversed else 0
                            for key,i in zip(keys,logits.tolist()):
                                records.append(dict(**key,arm=arm,t=t,view=source,reverse=reversed,
                                                    correct=int(i==expected),sign=int((i>=len(GAPS))==reversed)))
                v=h
        assert trace.calls==len(cases)*40
    d=pd.DataFrame(records)
    d.to_csv(R/f"{TAG}_{seed}_phase_native.csv.gz",index=False)
    (R/f"{TAG}_{seed}_phase_native_budget.json").write_text(json.dumps(dict(
        seed=seed,checkpoint=meta["sha256"],cases=len(cases),sample_denoiser_calls=trace.calls),indent=2)+"\n")
    print(d.groupby(["arm","view"])[["correct","sign"]].mean().round(5).to_string(),flush=True)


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
            repeat=model.prepare(prefix.repeat(len(MODES),1,1,1,1))
            for t in range(0,200,FRAMES):
                if t not in PULSES:
                    h,_=trace.issue(model,ctx,h,t)
                    continue
                trace.stages.clear()
                raw,a,b=model.core.issue(native,ctx[0],h,t)
                assert trace.stages==[99,66,33,0]
                z=model.context_fields(ctx,h,raw,a,b)
                phase=model.pair_features(h,raw)
                odd,even=phase.split(LATENT,1)
                fields=(phase,torch.cat((-odd,even),1),torch.zeros_like(phase))
                d=[model.decode(ctx,z,f) for f in fields]
                d.append(torch.zeros_like(raw))
                releases=[(raw+a+(b+delta)).contiguous() for delta in d]
                follow,_=trace.issue(model,repeat,torch.cat(releases).contiguous(),t+FRAMES)
                y=seq[:,:,t+FRAMES:t+2*FRAMES]
                z2=seq[:,:,t+2*FRAMES:t+3*FRAMES]
                keys=[dict(seed=seed,t=t,file=c["file"],condition=c["re"],origin=c["start"]) for c in batch]
                powers=torch.stack((d[0].square().mean(AXES),(d[0]-d[1]).square().mean(AXES),
                                    (d[0]-d[2]).square().mean(AXES)),1)
                for key,v in zip(keys,powers.cpu().tolist()):
                    geometry.append(dict(**key,branch_msq=v[0],sign_change_msq=v[1],feature_change_msq=v[2]))
                for scope,pack,target in (("current",releases,y),("next",follow.split(len(batch)),z2)):
                    for arm,p in zip(MODES,pack):
                        loss=measurements(p,target)
                        for key,values in zip(keys,loss.cpu().tolist()):
                            rows.append(dict(**key,mode=arm,scope=scope,**dict(zip(METRICS,values))))
                h=releases[0]
        expected=len(cases)*4*(200//FRAMES+len(PULSES)*len(MODES))
        assert trace.calls==expected
    table=pd.DataFrame(rows)
    table.to_csv(R/f"{TAG}_{seed}_probe_files.csv.gz",index=False)
    pd.DataFrame(geometry).to_csv(R/f"{TAG}_{seed}_probe_geometry.csv",index=False)
    (R/f"{TAG}_{seed}_probe_budget.json").write_text(json.dumps(dict(seed=seed,case_count=len(cases),
        t=PULSES,modes=MODES,checkpoint=meta["sha256"],step=meta["selected"],sample_denoiser_calls=expected),indent=2)+"\n")
    all_rows=pd.concat((table.assign(window="all"),table.assign(window=table.t.astype(str))))
    scores=[]
    for (scope,window),piece in all_rows.groupby(["scope","window"]):
        for metric in METRICS:
            values=piece.groupby(["condition","file","mode"])[metric].mean().unstack("mode")
            for control in MODES[1:]:
                q=(-values).assign(field_energy=values[control])
                scores.append(dict(seed=seed,scope=scope,window=window,metric=metric,candidate="ordered",
                                   control=control,**gain_difference(q,"ordered",control)))
    summary=pd.DataFrame(scores)
    summary.to_csv(R/f"{TAG}_{seed}_probe_paired.csv",index=False)
    print(summary.query('window=="all"').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("all","score","summary","probe","phase","runtime"))
    p.add_argument("--seeds",nargs="+",type=int,default=(42,))
    a=p.parse_args()
    native,dev=Native(),Episodes("dipred","dev")
    if a.task in ("all","score"):
        for seed in a.seeds:
            score(native,dev,seed,TAG,LEARNERS,model_for)
    if a.task in ("all","summary"):
        summarize(a.seeds,TAG,LEARNERS,model_for)
        controls(native,dev,a.seeds,tag=TAG,arms=ARMS,loader=model_for)
    if a.task in ("all","probe"):
        for seed in a.seeds:
            probe(native,dev,seed)
    if a.task in ("all","phase"):
        for seed in a.seeds:
            phase_transfer(native,dev,seed)
    if a.task in ("all","runtime"):
        for seed in a.seeds:
            runtime(native,dev,seed,TAG,LEARNERS,model_for)
