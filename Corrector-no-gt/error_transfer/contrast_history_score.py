"""Evaluate learned responses to the matched heads' correction contrast."""
import argparse
import json

import pandas as pd
import torch

from flow import Native
from .conditional_window_score import BATCH
from .contrast_history_training import ARMS,R,TAG,direction,trained
from .data import Episodes,groups
from .history_perturbation_score import probe_summary, runtime, score, summarize
from .matched_temporal_credit import Runner
from .output_residual_score import model_for as full_control

PULSES=(20,80,160)
STATES=(("nominal",0),*((arm,s) for arm in ARMS for s in (1,-1)))


def model_for(native,seed,arm,last=False,tag=TAG):
    if arm in ARMS:
        assert tag==TAG
        return trained(native,seed,arm,last)
    return full_control(native,arm,seed,"normal")


@torch.inference_mode()
def probe(native,data,seed,role,learners=ARMS,loader=model_for,pair_rows=None):
    horizon=200
    cases=data.cases(horizon,role,seed)
    if role=="fit":
        first={}
        for row in cases:
            first.setdefault(row["file"],row)
        cases=list(first.values())
    heads={arm:loader(native,seed,arm) for arm in (*learners,"field")}
    rows=[]
    with Runner(native,seed) as runner:
        for batch in groups(cases,BATCH):
            truth=data.load(batch,horizon)
            initial=truth[:,:,:20].contiguous()
            n=len(batch)
            ctx=runner.prepare(initial)
            repeated=runner.prepare(initial.repeat(len(STATES),1,1,1,1))
            h=initial
            for t in range(0,horizon,20):
                raw,simple,complete=runner.issue(ctx,h,t,t in PULSES)
                nominal=(raw+complete).contiguous()
                if t in PULSES:
                    put=[nominal]
                    put.extend(nominal+s*direction(complete,simple,k) for k,s in STATES[1:])
                    incoming=torch.cat(put).contiguous()
                    native_child,_,_=runner.issue(repeated,incoming,t+20,False)
                    feat=runner.feature
                    response=native_child-native_child[:n].repeat(len(STATES),1,1,1,1)
                    label=truth[:,:,40+t:60+t].repeat(len(STATES),1,1,1,1)
                    for learner,(net,_) in heads.items():
                        a,b=net(repeated[1],incoming,native_child,t+20,feat)
                        correction=a+b
                        delta=correction-correction[:n].repeat(len(STATES),1,1,1,1)
                        change=response+delta
                        released=native_child+a+b
                        e=released-label
                        within=e-e.mean(2,keepdim=True)
                        dims=(1,2,3,4)
                        if pair_rows is not None:
                            output=released.split(n)
                            uncorrected=native_child.split(n)
                            for j,arm in enumerate(ARMS,1):
                                va,vb=output[2*j-1:2*j+1]
                                ba,bb=uncorrected[2*j-1:2*j+1]
                                center=.5*(va+vb)-label[:n]
                                spread=.5*(va-vb)
                                raw_spread=.5*(ba-bb)
                                correction_spread=spread-raw_spread
                                parts=(center.square().mean(dims),spread.square().mean(dims),
                                       raw_spread.square().mean(dims),e[:n].square().mean(dims),
                                       (-raw_spread*correction_spread).mean(dims))
                                for case,v in zip(batch,torch.stack(parts,1).cpu().tolist()):
                                    pair_rows.append(dict(seed=seed,role=role,learner=learner,file=case["file"],
                                        origin=case["start"],condition=case["re"],t=t,intervention=arm,
                                        **dict(zip(("center_mse","half_response","raw_half_response",
                                                    "nominal_mse","compensation"),v))))
                        columns=(e.square().mean(dims),within.square().mean(dims),response.square().mean(dims),
                                 change.square().mean(dims),(-response*delta).mean(dims),delta.square().mean(dims))
                        values=torch.stack(columns,1).reshape(len(STATES),n,len(columns)).cpu().tolist()
                        for (arm,s),group in zip(STATES,values):
                            for case,v in zip(batch,group):
                                rows.append(dict(seed=seed,role=role,learner=learner,file=case["file"],
                                    origin=case["start"],condition=case["re"],t=t,intervention=arm,sign=s,
                                    **dict(zip(("mse","within","native_response","released_response",
                                                "cancellation_dot","corrector_response"),v))))
                h=nominal
        assert runner.calls==len(cases)*4*(horizon//20+len(PULSES)*len(STATES))
        return rows,dict(seed=seed,role=role,cases=len(cases),sample_calls=runner.calls,
                         parent=runner.full_sha,simple=runner.simple_sha,heads={k:m["sha256"] for k,(_,m) in heads.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("score","summary","probe","runtime"))
    p.add_argument("--seeds",type=int,nargs="+",default=(42,))
    a=p.parse_args()
    if a.task=="summary":
        summarize(a.seeds,TAG,ARMS,model_for)
        raise SystemExit
    native=Native()
    dev=Episodes("dipred","dev")
    if a.task=="probe":
        rows,meta=[],[]
        for role in ("dev","fit"):
            dataset=dev if role=="dev" else Episodes("dipred","fit")
            for seed in a.seeds:
                r,b=probe(native,dataset,seed,role)
                rows.extend(r)
                meta.append(b)
        table=pd.DataFrame(rows)
        table.to_csv(R/f"{TAG}_probe_files.csv.gz",index=False)
        (R/f"{TAG}_probe_budget.json").write_text(json.dumps(meta,indent=2)+"\n")
        probe_summary(table,TAG,"contrast",("field","reversed","own"),ARMS)
    else:
        for seed in a.seeds:
            {"score":score,"runtime":runtime}[a.task](native,dev,seed,TAG,ARMS,model_for)
