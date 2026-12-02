"""Measure the effect of learned exchange messages at a common arriving history."""
import argparse
import json

import pandas as pd
import torch

from flow import Native
from .boundary_supervision import release
from .conditional_window_corrector import R, TAG, trained
from .conditional_window_score import restore
from .data import Episodes, groups
from .full_residual import draw


@torch.inference_mode()
def fixed_history(native,data,seed,role,action):
    model,meta = trained(native,"coupled",seed)
    digest = restore(model,seed,"coupled",action)
    module = model.blocks[-1]
    horizon = 180
    cases = data.cases(horizon,role,seed)
    if role=="fit":
        first = {}
        for row in cases:
            first.setdefault(row["file"],row)
        cases = list(first.values())
    records = []
    trace,feature = [],[]
    sample_calls = 0

    def observe(_,args):
        nonlocal sample_calls
        if not trace:
            assert args[0].count_nonzero()==0
        trace.append(int(args[1][0]))
        sample_calls += len(args[0])

    def capture(_,args):
        if trace[-1]==0:
            feature.append(args[0])

    base = native.net.net
    hooks = (base.register_forward_pre_hook(observe),base.out.register_forward_pre_hook(capture))
    try:
        for batch in groups(cases,4):
            truth = data.load(batch,horizon)
            h = truth[:,:,:20].contiguous()
            ctx = model.prepare(h)
            for t in range(0,horizon,20):
                trace.clear()
                feature.clear()
                raw = draw(native,h)
                assert trace==[99,66,33,0] and len(feature)==1
                a,b = model(ctx,h,raw,t,feature[0])
                released = (raw+a+b).contiguous()
                if t in (20,80,160):
                    wanted = truth[:,:,20+t:40+t]
                    dims = (1,2,3,4)
                    ref = (released-wanted).square().mean(dims)
                    for mode in ("separate","reversed","bypass"):
                        if mode=="bypass":
                            model.blocks[-1] = module.block
                        else:
                            module.arm = mode
                        try:
                            c,d = model(ctx,h,raw,t,feature[0])
                        finally:
                            model.blocks[-1] = module
                            module.arm = "coupled"
                        shifted = raw+c+d
                        diff = shifted-released
                        wave = diff-diff.mean(2,keepdim=True)
                        vals = torch.stack((ref,(shifted-wanted).square().mean(dims),
                                             diff.square().mean(dims),wave.square().mean(dims)),1).cpu().tolist()
                        for row,value in zip(batch,vals):
                            records.append(dict(seed=seed,role=role,checkpoint=action,mode=mode,t=t,
                                                file=row["file"],condition=row["re"],origin=row["start"],
                                                weight_sha256=digest,**dict(zip(("reference","mse","energy","wave"),value))))
                h = released
    finally:
        for hook in hooks:
            hook.remove()
    assert sample_calls==len(cases)*horizon//20*4
    return records,dict(seed=seed,role=role,checkpoint=action,sample_calls=sample_calls,
                        cases=len(cases),weight_sha256=digest,params=meta["parameters"])


def parent_gradient(native,data,seed):
    model,_ = trained(native,"coupled",seed)
    case = data.cases(40,"fit",seed)[0]
    seq = data.load([case],40)
    initial = seq[:,:,:20].contiguous()
    ctx = model.prepare(initial)
    views = []
    labels = []
    block = model.blocks[-1]

    def record(_,args):
        labels.append(int(args[1][0]))

    def capture(_,args,output):
        views.append(output)

    detector = native.net.net.register_forward_pre_hook(record)
    handles = (block.mean_output.register_forward_hook(capture),block.wave_output.register_forward_hook(capture))
    try:
        try:
            first,_ = release(model,native,ctx,initial,0)
        finally:
            for h in handles:
                h.remove()
        assert len(views)==2
        later,_ = release(model,native,ctx,first,20)
        loss = (later-seq[:,:,40:60]).square().mean()
        g = torch.autograd.grad(loss,(first,*views))
    finally:
        detector.remove()
    assert labels==[99,66,33,0]*2
    assert all(v.isfinite().all() and v.norm()>0 for v in g)
    assert all(not p.requires_grad for p in native.net.parameters())
    return dict(seed=seed,file=case["file"],labels=labels,
                first_release_gradient=float(g[0].norm()),
                first_mean_output_gradient=float(g[1].norm()),
                first_wave_output_gradient=float(g[2].norm()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",nargs="+",type=int,default=(42,))
    args=parser.parse_args()
    native=Native()
    rows,info,proof=[],[],[]
    for role in ("fit","dev"):
        data=Episodes("dipred",role)
        for seed in args.seeds:
            for action in ("normal","last"):
                scores,budget=fixed_history(native,data,seed,role,action)
                rows.extend(scores)
                info.append(budget)
            if role=="fit":
                proof.append(parent_gradient(native,data,seed))
    df=pd.DataFrame(rows)
    df.to_csv(R/f"{TAG}_exchange_files.csv.gz",index=False)
    (R/f"{TAG}_exchange_audit.json").write_text(json.dumps(dict(budget=info,gradient=proof),indent=2)+"\n")
    out=[]
    for (seed,role,action,mode),part in df.groupby(["seed","role","checkpoint","mode"]):
        values=part.groupby(["condition","file"])[["reference","mse","energy","wave"]].mean().groupby(level=0).mean()
        for condition,v in [("equal_Re",values.mean()),*values.iterrows()]:
            out.append(dict(seed=seed,role=role,checkpoint=action,mode=mode,condition=condition,
                            mse_increase_pct=100*(v.mse/v.reference-1),energy_relative_pct=100*v.energy/v.reference,
                            wave_relative_pct=100*v.wave/v.reference))
    q=pd.DataFrame(out)
    q.to_csv(R/f"{TAG}_exchange_summary.csv",index=False)
    print(q.query('condition=="equal_Re"').round(6).to_string(index=False),flush=True)
