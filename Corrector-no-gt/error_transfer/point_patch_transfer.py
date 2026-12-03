"""Separate neighboring coefficient transport from temporal memory at exactly equal capacity."""
import argparse
import copy
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from flow import Native, fields, records, sha
from .data import Episodes
from .parent_innovation_denoising_score import gain_difference
from .score_signed_field import PERIODS, evaluate
from .source_patch_chart import SOURCE_ASSET, SourceChart
from .train_source_patch_chart import TAG as REFERENCE_TAG, load as spatial_load
from .train_signed_field import R, ROOT, load as load_model, partitions, plan, train

TAG = "point_patch_transfer"


class PointSourceChart(SourceChart):
    def __init__(self, arm):
        if arm!="energy_point":
            raise ValueError(arm)
        super().__init__("energy_spatial")
        # 64 + 16 + 64 parameters, the same as the spatial 4 x 4 x 3 x 3 kernel.
        # All neighboring context features in the current drive remain available.
        self.transport = nn.Sequential(nn.Conv2d(4,16,1),nn.SiLU(),nn.Conv2d(16,4,1,bias=False))
        nn.init.zeros_(self.transport[0].bias)
        nn.init.normal_(self.transport[-1].weight,std=.03)
        assert sum(p.numel() for p in self.parameters())==3039


def paths(arm,seed):
    stem = f"{TAG}_{arm}_{seed}"
    return ROOT/"weights"/(stem+".pt"), ROOT/"weights"/(stem+"_resume.pt"), R/(stem+"_curve.csv")


@torch.inference_mode()
def location(model,h,b):
    first = model.parts(h,b)[2]
    def add(_,args,y):
        changed = y.clone()
        changed[::h.size(2),0,4,8] += 1.
        return changed
    hook = model.innovation.register_forward_hook(add)
    try:
        later = model.parts(h,b)[2]
    finally:
        hook.remove()
    change = later-first
    inside = change[:,1,:,4,8].norm().item()
    outside = change[:,1].clone()
    outside[:,:,4,8]=0.
    return dict(next_cell=inside,next_neighbors=outside.norm().item())


def score(native,held,seed):
    dev = Episodes("dipred","dev")
    point,ledger = load_model("energy_point",seed,PointSourceChart,paths)
    spatial,original = spatial_load("energy_spatial",seed)
    assert (ledger["schedule"],ledger["steps"],ledger["calls"])==(original["schedule"],original["steps"],original["calls"])
    assert torch.equal(point.basis,spatial.basis) and torch.equal(point.asset_digest,spatial.asset_digest)
    trimmed = copy.deepcopy(spatial)
    with torch.no_grad():
        kernel = trimmed.transport.weight
        center = kernel[:,:,1,1].clone()
        kernel.zero_()
        kernel[:,:,1,1] = center
    x = fields([dict(records("development")[0],start=0)],0,20)
    b = native(x)
    h,b = ((v-native.mean)/native.std for v in (x,b))
    probe = {k:location(net,h,b) for k,net in (("spatial",spatial),("point",point),("center_only",trimmed))}
    assert probe["spatial"]["next_neighbors"]>0
    for k in ("point","center_only"):
        assert probe[k]["next_neighbors"]==0 and probe[k]["next_cell"]>0
    data = pd.read_csv(R/f"{REFERENCE_TAG}_{seed}_windows.csv.gz")
    data = [data[data.arm.isin(["energy_instant","energy_spatial","simple"])]]
    for role,ds in (("source_selection",held),("development",dev)):
        panels = [("paired400",400)]
        if role=="development":
            panels.append(("long800",800))
        for panel,horizon in panels:
            cases = ds.cases(horizon,"dev")
            for label,model in (("energy_point",point),("center_only",trimmed)):
                obs = evaluate(native,model,ds,cases,horizon,label)
                data.append(obs.assign(dataset=role,panel=panel,seed=seed))
    stem = f"{TAG}_{seed}"
    data = pd.concat(data,ignore_index=True)
    data.to_csv(R/(stem+"_windows.csv.gz"),index=False)
    (R/(stem+"_audit.json")).write_text(json.dumps(dict(point=ledger,spatial=original,impulse=probe,
        fixed_chart_sha256=sha(SOURCE_ASSET)),indent=2)+"\n")
    print(seed,probe,flush=True)


def summary(seeds):
    keys = ["dataset","panel","condition","file","origin","t","arm"]
    frames = [pd.read_csv(R/f"{TAG}_{s}_windows.csv.gz").set_index(keys).sort_index() for s in seeds]
    assert all(frames[0].index.equals(x.index) for x in frames)
    data = sum(x[["mse","within","frame_difference"]] for x in frames)/len(frames)
    out=[]
    for (ds,panel),rows in data.reset_index().groupby(["dataset","panel"]):
        for lo,hi in PERIODS:
            subset = rows[(rows.t>=lo-1)&(rows.t<hi)]
            if subset.empty or subset.t.max()!=hi-20:
                continue
            for metric in ("mse","within","frame_difference"):
                v=subset.groupby(["condition","file","arm"])[metric].mean().unstack()
                for arm,ctrl in (("energy_spatial","energy_point"),("energy_spatial","center_only"),
                                 ("energy_point","energy_instant"),("energy_point","simple")):
                    result=gain_difference((-v).assign(field_energy=v[ctrl]),arm,ctrl)
                    out.append(dict(dataset=ds,panel=panel,lo=lo,hi=hi,metric=metric,candidate=arm,
                                    control=ctrl,seeds=len(seeds),**result))
    table=pd.DataFrame(out)
    table.to_csv(R/(TAG+"_"+"_".join(map(str,seeds))+"_paired.csv"),index=False)
    print(table.query('metric=="mse" and panel=="paired400" and lo==21 and hi==200').to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("fit","score","summary"))
    parser.add_argument("--seeds",nargs="+",type=int,default=(42,7))
    args=parser.parse_args()
    if args.task=="summary":
        summary(args.seeds)
    else:
        native=Native()
        fit,held=partitions(Episodes("dipred","fit"))
        for seed in args.seeds:
            if args.task=="fit":
                train(native,fit,held,plan(fit,seed),"energy_point",seed,PointSourceChart,paths)
            else:
                score(native,held,seed)
