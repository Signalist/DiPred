"""Attribute the actually issued free increments with the original learned forecast direction."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from blend_state_model import StateReader, projection
from fit_anchor import OUT as FIT, SEEDS, contexts_deploy, contexts_source, packet, variants
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from issue_anchor import HERE, data
from kinematics_data import digest

OUT=HERE/"direction_audit"
ARMS=("native_free","native_state","scalar_mix","observation_only","observation_query")


@torch.inference_mode()
def predict(p,arm,path,ids):
    variant,style=variants(p,arm)
    net=StateReader(p.full.shape[1]).cuda().eval()
    trusted(path,"step480.pt")
    net.load_state_dict(torch.load(path/"step480.pt",map_location="cpu",weights_only=True))
    ix=torch.as_tensor(ids,device=p.centre.device)
    return torch.cat([net(variant,k,style)[0] for k in ix.split(18)])


def split_action(delta,axis,error):
    dims=(1,2,3,4)
    along=projection(delta,axis)
    outside=delta-along
    delta_mean=delta.mean(2,keepdim=True)
    error_mean=error.mean(2,keepdim=True)
    a=(2*error*along-along.square()).mean(dims)
    b=(2*error*outside-outside.square()).mean(dims)
    g=(error.square()-(error-delta).square()).mean(dims)
    assert bool((along*outside).mean(dims).abs().max()<5e-8)
    torch.testing.assert_close(a+b,g,rtol=3e-4,atol=5e-8)
    return {k:v.cpu().numpy() for k,v in dict(
        along_energy=along.square().mean(dims),outside_energy=outside.square().mean(dims),
        along_gain=a,outside_gain=b,net_gain=g,base_mse=error.square().mean(dims),
        mean_gain=(2*error_mean*delta_mean-delta_mean.square()).mean(dims),
        dynamic_gain=g-(2*error_mean*delta_mean-delta_mean.square()).mean(dims)).items()}


@torch.inference_mode()
def evaluate_case(views,tag,seeds):
    out=[]
    for scope,rs,raw,book,ids,_ in views:
        p=packet(raw,book)
        y=raw["y"][ids].cuda()
        base=p.centre[ids]
        axis=p.axis[ids]
        rows=rs.iloc[ids][["domain","panel","file","rate","origin","input_sha256"]]
        for seed in seeds:
            paths=FIT/str(seed)/str(tag)
            pred={arm:predict(p,arm,paths/arm,ids) for arm in ARMS}
            for arm,point in pred.items():
                out.append(rows.assign(scope=scope,arm=arm,seed=seed,
                           **split_action(point-base,axis,y-base)))
            state=pred["native_free"]
            old=pred["observation_only"]
            out.append(rows.assign(scope=scope,arm="native_free_vs_observed",seed=seed,
                                   **split_action(state-old,axis,y-old)))
    return pd.concat(out,ignore_index=True)


def run(seeds,scope):
    OUT.mkdir(exist_ok=True)
    d=OUT/scope
    d.mkdir(exist_ok=True)
    rows,raw,stamp=data("source")
    sample=[]
    if scope=="source":
        for tag in range(4):
            _,_,views=contexts_source(rows,raw,stamp,tag)
            sample.append(evaluate_case(views,tag,seeds))
    else:
        _,_,views=contexts_deploy(rows,raw,stamp)
        sample.append(evaluate_case(views,"deployment",seeds))
    a=pd.concat(sample,ignore_index=True)
    a.to_csv(d/"windows.csv.gz",index=False,compression=GZIP)
    vals=["along_energy","outside_energy","along_gain","outside_gain","net_gain","base_mse","mean_gain","dynamic_gain"]
    keys=["scope","domain","panel","arm","rate","file","seed"]
    file=a.groupby(keys)[vals].mean().reset_index()
    file.to_csv(d/"files.csv.gz",index=False,compression=GZIP)
    x=file.groupby(keys[:-1])[vals].mean().groupby(level=[0,1,2,3,5]).mean().groupby(level=[0,1,2,3]).mean()
    for k in ["along_gain","outside_gain","net_gain","mean_gain","dynamic_gain"]:
        x[k+"_pct_of_base"]=100*x[k]/x.base_mse
    x.reset_index().to_csv(d/"summary.csv",index=False)
    save(d,code=digest(Path(__file__)),scope=scope,seeds=list(seeds),source=stamp,
         new_native_denoises=0,new_confirmation_opened=0)
    print(x.reset_index().query('arm in ["native_free","native_free_vs_observed"]')[
          ["scope","domain","panel","arm","along_gain_pct_of_base","outside_gain_pct_of_base","net_gain_pct_of_base"]].round(4).to_string(index=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scope",choices=("source","dev"),required=True)
    cli.add_argument("--seeds",type=int,choices=SEEDS,nargs="+",default=list(SEEDS))
    cfg=cli.parse_args()
    setup()
    run(tuple(dict.fromkeys(cfg.seeds)),cfg.scope)
