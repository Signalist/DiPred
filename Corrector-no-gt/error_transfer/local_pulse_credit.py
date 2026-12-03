"""Measure the signed effect of localized upstream-window corrections on the realized next window."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from flow import CHECKPOINT, Native, sha
from .data import Episodes, ROOT, groups
from .matched_full_score import load

TAG = "local_pulse_credit"
R = ROOT / "results"
FRAMES = 20
HORIZON = 200
PULSES = (20,80,160)
REGIONS = 4
HALVES = 2
KINDS = ("ordered","reverse","level")
MODES = tuple((half,region,kind) for half in range(HALVES) for region in range(REGIONS) for kind in KINDS)
DOSE = .06
BATCH = 4
BRANCH_BATCH = 8
FEATURES = 5*2*2*2*2+7


def cases(dataset, role, seed):
    all_cases = dataset.cases(HORIZON,role,seed)
    if role == "dev":
        return all_cases
    per_file = {}
    for case in all_cases:
        per_file.setdefault(case["file"],[]).append(case)
    return [v[i] for v in per_file.values() for i in (0,2)]


class Trajectory:
    def __init__(self, native):
        self.native = native
        self.stages = []
        self.calls = 0

    def observe(self, _, args):
        if not self.stages:
            assert args[0].count_nonzero() == 0
        self.stages.append(int(args[1][0]))
        self.calls += len(args[0])

    def __enter__(self):
        self.handle = self.native.net.net.register_forward_pre_hook(self.observe)
        return self

    def __exit__(self, *args):
        self.handle.remove()

    def issue(self, model, ctx, h, t):
        self.stages.clear()
        raw,a,b = model.issue(self.native,ctx,h,t)
        assert self.stages == [99,66,33,0]
        return (raw+a+b).contiguous(), raw


def samples(context, h, raw, prediction, prefix, t):
    """Return legal, same-energy pulse directions and local covariates."""
    center, scale = context[:2]
    correction = prediction-raw
    half_frames = FRAMES//HALVES
    cells = raw.shape[-1]//REGIONS
    assert raw.shape[-1] == REGIONS*cells
    fade = torch.sin(torch.pi*(torch.arange(cells,device=raw.device)+.5)/cells).square()
    pulse, descriptors = [], []
    for half in range(HALVES):
        left = half*half_frames
        ts = slice(left,left+half_frames)
        for region in range(REGIONS):
            low = region*cells
            xs = slice(low,low+cells)
            slab = correction[:,:,ts,:,xs]
            average = slab.mean(2,keepdim=True)
            variation = slab-average
            padding = (low, raw.shape[-1]-low-cells, 0,0,left,FRAMES-left-half_frames)
            common = [(field[:,:,ts,:,xs]-center[:,:,:,:,xs])/scale for field in (h,raw,prefix)]
            common.append(slab/scale)
            for ki,source in enumerate((variation,variation.flip(2),average.expand_as(slab))):
                local = source*fade
                direction = F.pad(local,padding)
                # Preserve exact support and normalize both signs before evaluating either target.
                power = direction.square().mean((1,2,3,4),keepdim=True)
                valid = power > (1.e-5*scale).square()
                delta = direction * torch.where(valid, DOSE*scale/power.clamp_min(1.e-24).sqrt(),0.)
                pulse.append(delta)
                area = torch.cat((*common,delta[:,:,ts,:,xs]/scale),dim=1)
                state = F.adaptive_avg_pool3d(area,(2,2,2)).flatten(1)
                labels = raw.new_tensor([t/(t+80), float(half), region/(REGIONS-1),
                                         float(ki==0),float(ki==1),float(ki==2)])
                described = torch.cat((state,labels.expand(len(raw),-1),
                                       (power/scale.square()).flatten(1).log1p()),dim=1)
                descriptors.append(described)
    assert len(pulse)==len(MODES) and descriptors[0].shape[1]==FEATURES
    return torch.stack(pulse), torch.stack(descriptors)


def moments(first, later, truth_now, truth_next, base_now, base_next):
    """True physical gains and antisymmetric response of each plus/minus pair."""
    dim = (2,3,4,5)
    def square(x):
        return x.square().mean(dim)
    def response(pair, truth, base):
        plus,minus = pair
        odd = .5*(plus-minus)
        even = .5*(plus+minus)-base
        return (square(plus-truth), square(minus-truth), square(odd), square(even),
                ((truth-base)*odd).mean(dim))
    return torch.stack((*response(first,truth_now,base_now),*response(later,truth_next,base_next)),dim=-1)


@torch.inference_mode()
def collect(native, dataset, role, seed):
    model,digest,_ = load(native,"independent",seed)
    values, covariates, check = [], [], []
    selected = cases(dataset,role,seed)
    with Trajectory(native) as trace:
        for step,batch in enumerate(groups(selected,BATCH)):
            truth = dataset.load(batch,HORIZON)
            prefix = truth[:,:,:FRAMES].contiguous()
            context = model.prepare(prefix)
            h = prefix
            for t in range(0,HORIZON-FRAMES,FRAMES):
                prediction,raw = trace.issue(model,context,h,t)
                if t in PULSES:
                    direction,feature = samples(context,h,raw,prediction,prefix,t)
                    base_child,_ = trace.issue(model,context,prediction,t+FRAMES)
                    actual = truth[:,:,FRAMES+t:2*FRAMES+t]
                    future = truth[:,:,2*FRAMES+t:3*FRAMES+t]
                    loss_now = (prediction-actual).square().mean((1,2,3,4))
                    loss_next = (base_child-future).square().mean((1,2,3,4))
                    chunks = []
                    for idx in range(0,len(MODES),BRANCH_BATCH):
                        delta = direction[idx:idx+BRANCH_BATCH]
                        plus,minus = prediction+delta,prediction-delta
                        history = torch.cat((plus,minus),dim=0).flatten(0,1).contiguous()
                        many = model.prepare(prefix.repeat(2*len(delta),1,1,1,1))
                        child,_ = trace.issue(model,many,history,t+FRAMES)
                        children = child.unflatten(0,(2,len(delta),len(batch)))
                        chunks.append(moments((plus,minus),children,actual,future,prediction,base_child))
                    trajectory = torch.cat(chunks).cpu().numpy()
                    power = direction.square().mean((2,3,4,5)).cpu().numpy()
                    expected = (DOSE*context[1]).square().view(1,len(batch)).expand_as(direction[:,:,0,0,0,0])
                    observed = direction.square().mean((2,3,4,5))
                    good = observed.gt(0)
                    aud = (observed[good]-expected[good]).abs().max().item() if good.any() else 0.
                    check.append(aud)
                    labels = ("now_plus","now_minus","now_odd","now_even","now_dot",
                              "next_plus","next_minus","next_odd","next_even","next_dot")
                    units = context[1].flatten().square().cpu().numpy()
                    covariates.append(feature.flatten(0,1).cpu().numpy())
                    for j,(half,region,kind) in enumerate(MODES):
                        for k,r in enumerate(batch):
                            info = dict(role=role,seed=seed,file=r["file"],condition=r["re"],origin=r["start"],
                                        t=t,mode=j,half=half,region=region,kind=kind,
                                        base_now=float(loss_now[k]),base_next=float(loss_next[k]),
                                        prefix_var=float(units[k]),input_energy=power[j,k])
                            values.append(dict(**info,**dict(zip(labels,trajectory[j,k]))))
                h = prediction
            if step%8==0:
                print(role,seed,step+1,"batches",trace.calls,flush=True)
        expected_calls = len(selected)*4*((HORIZON//FRAMES-1)+len(PULSES)*(1+2*len(MODES)))
        assert trace.calls == expected_calls
    table = pd.DataFrame(values)
    features = np.concatenate(covariates)
    assert len(table)==len(selected)*len(PULSES)*len(MODES)==len(features)
    assert np.isfinite(features).all() and max(check)<1.e-8
    return table,features,dict(seed=seed,role=role,cases=len(selected),fit_files=len({r["file"] for r in selected}),
                               horizon=HORIZON,pulses=PULSES,modes=len(MODES),dose=DOSE,
                               native_calls=trace.calls,max_energy_error=max(check),reference=digest,
                               backbone=sha(CHECKPOINT),code=sha(Path(__file__)))


def run_collection(seed, roles):
    native = Native()
    for role in roles:
        data = Episodes("dipred",role)
        table,inputs,meta = collect(native,data,role,seed)
        name = f"{TAG}_{seed}_{role}"
        table.to_csv(R/f"{name}_files.csv.gz",index=False)
        np.savez_compressed(R/f"{name}_features.npz",x=inputs)
        for key in ("files.csv.gz","features.npz"):
            meta[key] = sha(R/f"{name}_{key}")
        (R/f"{name}_budget.json").write_text(json.dumps(meta,indent=2)+"\n")
        print(role,seed,len(table),meta["native_calls"],flush=True)
        del data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",default=(42,))
    p.add_argument("--roles",choices=("fit","dev"),nargs="+",default=("fit","dev"))
    a = p.parse_args()
    for seed in a.seeds:
        run_collection(seed,a.roles)
