"""Check for a remaining support direction after the independently trained history issue."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from issue_lookup import LookupIssue
from kinematics_data import digest
from learned_lookup import batch, center, format_data, slices, weights
from local_data import load_pool
from oracle_panel import metrics
from projected_phase import select, weighting
from readout_data import FIT, VALID
from space_time import restore


OUT = Path(__file__).resolve().parent/"after_history"
ARMS = ("learned","mistimed","history_only")
COLS = ("mse","dynamic","mean_field","lag1","lag4","late5")


def unpack(value,basis):
    n = len(value)
    return center(restore(value.reshape(n,4,4,20,4).double()@basis.double()))


@torch.inference_mode()
def directions(runs,prepared,part):
    outputs = {}
    offset = None
    for arm, run in runs.items():
        f,b,h,y = batch(prepared,part,arm)
        stack = []
        hook = run.net.direct.register_forward_hook(lambda _module,_ins,v:stack.append(v))
        try:
            v,_,p = run.net(f)
        finally:
            hook.remove()
        transported = .75*stack.pop().tanh()[...,-1,None]*(p.double()@f["errors"])
        outputs[arm] = unpack(transported,b)
        if arm == "history_only":
            offset = unpack(v,b)
    assert offset is not None
    denom = offset.square().mean((1,2,3,4),keepdim=True).clamp_min(1e-12)
    novelty = {k:v-offset*(v*offset).mean((1,2,3,4),keepdim=True)/denom for k,v in outputs.items()}
    return h+offset,y,{"raw":outputs,"orthogonal":novelty}


def products(v,y,h):
    return (v.square().flatten(1).mean(1),(v*center(y-h)).flatten(1).mean(1))


def solve(runs,sets,indices,scales):
    out = {}
    for data,index,mass in zip(sets,indices,(.6,.4)):
        prepared = format_data(data,index,runs["learned"].support)
        window_weight = weighting(index,scales,mass)
        for part in slices(len(index),batch=20):
            h,y,options = directions(runs,prepared,part)
            factor = h.new_tensor(window_weight[part]).double()
            for name,arms in options.items():
                for arm,v in arms.items():
                    energy,dot = products(v,y,h)
                    before=out.get((name,arm),torch.zeros(2,device=h.device,dtype=torch.float64))
                    out[name,arm] = before + torch.stack(((factor*energy).sum(),(factor*dot).sum()))
        print("Measured fit-set physical alignment on",len(index),"real windows",flush=True)
    return {k:float((v[1]/v[0].clamp_min(1e-16)).clamp(0,2)) for k,v in out.items()}


def score(runs,data,index,a):
    prepared = format_data(data,index,runs["learned"].support)
    output = []
    for part in slices(len(index),batch=20):
        h,y,options = directions(runs,prepared,part)
        e = y-h
        tags = index.iloc[part].to_dict("records")
        output.extend(dict(t,arm="fixed",mode=mode,**dict(zip(COLS,vals)))
                      for mode in options for t,vals in zip(tags,metrics(e).tolist()))
        for mode,arms in options.items():
            for arm,v in arms.items():
                gain = a[mode,arm]
                energy,dot = products(v,y,h)
                bound = dot.clamp_min(0).square()/energy.clamp_min(1e-20)
                scores = torch.cat((metrics(e-gain*v),energy[:,None],dot[:,None],bound[:,None]),dim=-1)
                out = (*COLS,"energy","dot","nonnegative_scale_room")
                output.extend(dict(t,arm=arm,mode=mode,**dict(zip(out,vals))) for t,vals in zip(tags,scores.tolist()))
    return pd.DataFrame(output)


def compare(table,path):
    keys = ["role","domain","file","rate","stratum","mode","arm"]
    summary = table.groupby(keys)[[*COLS,"energy","dot","nonnegative_scale_room"]].mean().reset_index()
    summary.to_csv(path/"files.csv",index=False)
    vals = []
    for (domain,stratum,mode),g in summary.groupby(["domain","stratum","mode"]):
        for a in ARMS:
            for b in sorted(set(g.arm)-{a}):
                for tick in ("mse","dynamic","lag4"):
                    r = paired(g[g.arm.isin((a,b))],tick,"arm",a,b)
                    vals.append(dict(domain=domain,stratum=stratum,mode=mode,arm=a,reference=b,metric=tick,**r))
    pd.DataFrame(vals).to_csv(path/"paired.csv",index=False)


def main():
    runs = {a:LookupIssue(a) for a in ARMS}
    data,i,source = load_pool(FIT)
    active,j,issue = select("fit")
    ch = solve(runs,(data,active),(i,j),weights(data,i))
    del data,active
    d = dict(code=digest(Path(__file__)),training=source,activity_issue=issue["cache_sha"],
             no_added_denoises=True,independent_confirmation_opened=0,
             fixed_fit_gains={f"{k[0]}/{k[1]}":v for k,v in ch.items()},panels={})
    for name in ("activity","canonical"):
        if name == "activity":
            pool,index,_ = select("development")
        else:
            pool,index,_ = load_pool(VALID)
            index["stratum"] = "canonical"
        table = score(runs,pool,index,ch)
        assert len(table)==8*len(index)
        p = OUT/name
        p.mkdir(parents=True,exist_ok=True)
        table.to_csv(p/"windows.csv.gz",index=False)
        compare(table,p)
        d["panels"][name]=dict(windows=len(index),rows=len(table))
        print("Checked support after the X-only refit",name,len(index),flush=True)
    (OUT/"receipt.json").write_text(json.dumps(d,indent=2)+"\n")


if __name__=="__main__":
    main()
