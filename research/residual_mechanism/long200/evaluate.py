"""Paired autonomous paths and local versus free-feedback attribution on physical leads."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from research.structured_residual.core import Native
from research.simpleres_regression.history import old
from research.residual_20to20.data import digest
from ..common import base_model,configure
from .data import LONG,C,get
from .roll import collect,load_head

BASELINES=["native","simple","pdf"]
BLOCK=["direct","anchor","recent","anchor_only","anchor_replace","anchor_disabled",
       "direct_common_closed","anchor_common_closed","direct_common_shared","anchor_common_shared",
       "common_simple","parallel"]
SINGLE=["direct","anchor"]
SPECIAL=["single_direct","single_anchor"]
DETACHED=["trajectory_direct_detach","trajectory_anchor_detach"]
INPUT_CONTROL=["trajectory_no_initial","trajectory_direct_masked"]
TRAJECTORY=["trajectory_direct","trajectory_anchor","trajectory_recent","trajectory_anchor_replace","trajectory_anchor_disabled"]
RAW=LONG/"leads"
RAW.mkdir(exist_ok=True)


def flat(field):
    return field.transpose(1,2).flatten(2,3)


def lead_mean(x):
    return x.mean((-1,-2)).cpu().numpy()


def scores(p,reference,local,y):
    p,reference,local,y=map(flat,(p,reference,local,y))
    if not torch.isfinite(p).all() or max(float(v.abs().nan_to_num().max()) for v in (p,reference,local))>20:
        p,reference,local,y=(v.double() for v in (p,reference,local,y))
    residual=y-reference
    change=p-reference
    err=y-p
    out=dict(mse=lead_mean(err.square()),base=lead_mean(residual.square()),
             A=lead_mean(2*residual*change),Q=lead_mean(change.square()),
             local_A=lead_mean(2*(y-local)*(p-local)),local_Q=lead_mean((p-local).square()),
             local_mse=lead_mean((y-local).square()))
    for x,name in [(p,"pred"),(y,"truth"),(reference,"base"),(err,"error"),(residual,"residual")]:
        blocks=x.unflatten(2,(10,20))
        centered=blocks-blocks.mean(3,keepdim=True)
        out[name+"_fluct"]=lead_mean(centered.square().flatten(2,3))
        if name in ("error","residual"):
            out[name+"_mean"]=lead_mean(blocks.mean(3).square())
        out[name+"_increment"]=lead_mean(x.diff(dim=2).square())
    for iy in (0,1):
        for ix in (0,1):
            reg=(Ellipsis,slice(16*iy,16*(iy+1)),slice(32*ix,32*(ix+1)))
            out[f"region{iy}{ix}"]=lead_mean(err[reg].square())
    # A diverged field has no finite score. Keep every original lead and its NaNs.
    for reference_key,a_key,q_key in [("base","A","Q"),("local_mse","local_A","local_Q")]:
        left=out[reference_key]-out["mse"]
        right=out[a_key]-out[q_key]
        valid=np.isfinite(left)&np.isfinite(right)
        np.testing.assert_allclose(left[valid],right[valid],atol=3e-9,rtol=.001)
    return out


@torch.no_grad()
def run(role,stage):
    configure()
    native=Native()
    h0,raw,y,meta=get(role)
    h0,raw,y=(x.cuda() for x in (h0,raw,y))
    if stage=="heads":
        lock=json.loads((LONG/"lock.json").read_text())
        for path,expected in lock["weights"].items():
            assert digest(LONG/path)==expected
    for stride in (20,1):
        if (stage=="single" and stride!=1) or (stage in ("trajectory","detach","input") and stride!=20): continue
        for seed in C["seeds"]:
            spec=base_model(seed)
            names=(BASELINES if stride==20 else BASELINES[:2]) if stage=="base" else (BLOCK if stride==20 else SINGLE)
            if stage=="input": names=INPUT_CONTROL
            if stage=="detach": names=DETACHED
            if stage=="single": names=SPECIAL
            if stage=="trajectory": names=TRAJECTORY
            def dest(name): return RAW/f"{role}-{stride}-{name}-{seed}.npz"
            if all(dest(k).exists() for k in names):
                continue
            local_base=collect(native,h0,spec,stride=stride)[3]
            for name in names:
                if dest(name).exists(): continue
                if name=="native":
                    p=raw if stride==20 else collect(native,h0,stride=stride)[3]
                    local=p
                elif name=="simple":
                    local=p=local_base
                elif name=="pdf":
                    _,_,local,p=collect(native,h0,old=old(seed))
                elif name=="common_simple":
                    _,_,local,p=collect(native,h0,spec,shared=True)
                elif name.startswith("single_"):
                    from .single import load_single
                    _,_,local,p=collect(native,h0,spec,load_single(name,seed),stride=1)
                elif name.startswith("trajectory_"):
                    from .trajectory import load_trajectory
                    kind=name if name.endswith("_detach") or name=="trajectory_no_initial" else "_".join(name.split("_")[:2])
                    edit="replace" if name.endswith("_replace") else "no_operator" if name.endswith("_disabled") else None
                    if name.endswith("_masked"): edit="mask_initial"
                    _,_,local,p=collect(native,h0,spec,load_trajectory(kind,seed),edit=edit)
                elif name=="parallel":
                    from .parallel import issue
                    local=local_base
                    p=issue(h0,raw[:,0],spec,seed)
                else:
                    kind=name.split("_")[0] if name!="anchor_only" else name
                    head,_=load_head(kind,seed,"common" if "common" in name else "own")
                    edit="replace" if name.endswith("_replace") else "no_operator" if name.endswith("_disabled") else None
                    _,_,local,p=collect(native,h0,spec,head,stride=stride,shared=name.endswith("_shared"),edit=edit)
                output=scores(p,local_base,local,y)
                np.savez_compressed(dest(name),**output,trajectory=np.array([r["file"] for r in meta]),
                                    start=np.array([r["start"] for r in meta]))
                print(role,stride,seed,name,output["mse"].mean(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["base","heads","single","trajectory","detach","input"])
    parser.add_argument("roles",nargs="*",default=["selection","assessment","confirmation"])
    args=parser.parse_args()
    for role in args.roles: run(role,args.stage)
