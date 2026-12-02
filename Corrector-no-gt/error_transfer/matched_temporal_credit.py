"""Isolate the temporal part of the matched full-residual model on actual DiPred rollouts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .contrast_evolution_score import components
from .data import Episodes, ROOT, groups
from .full_residual import draw
from .matched_full_score import KEYS, PERIODS, load, name
from .parent_innovation_denoising_score import gain_difference

TAG = "matched_temporal_credit"
R = ROOT / "results"
SEEDS = (42, 7)
MODES = ("simple", "full", "full_mean", "full_wave", "reversed", "opposite")
PULSES = (20, 80, 160)
TAIL = 4


def components_of_difference(simple, full):
    difference = full-simple
    mean = difference.mean(2, keepdim=True)
    wave = difference-mean
    return mean, wave


def combine(raw, simple, full, modes):
    mean, wave = components_of_difference(simple, full)
    result = {}
    for mode in modes:
        if mode == "simple":
            correction = simple
        elif mode == "full":
            correction = full
        elif mode == "full_mean":
            correction = simple+mean
        elif mode == "full_wave":
            correction = simple+wave
        elif mode == "reversed":
            correction = simple+mean+wave.flip(2)
        elif mode == "opposite":
            correction = simple+mean-wave
        else:
            raise ValueError(mode)
        result[mode] = raw+correction
    return result


class Runner:
    def __init__(self, native, seed):
        self.native = native
        self.full, self.full_sha, _ = load(native,"independent",seed)
        self.simple, self.simple_sha, _ = load(native,"matched_simple",seed)
        self.stages = []
        self.feature = None
        self.calls = 0

    def __enter__(self):
        backbone = self.native.net.net
        self.hooks = (backbone.register_forward_pre_hook(self.audit),
                      backbone.out.register_forward_pre_hook(self.capture))
        return self

    def __exit__(self, *exc):
        for hook in self.hooks:
            hook.remove()

    def audit(self, _, args):
        if not self.stages:
            assert args[0].count_nonzero()==0
        self.stages.append(int(args[1][0]))
        self.calls += len(args[0])

    def capture(self, _, args):
        if self.stages[-1]==0:
            self.feature = args[0]

    def prepare(self, x):
        return self.simple.prepare(x), self.full.prepare(x)

    def issue(self, ctx, h, t, need_simple=True):
        self.stages.clear()
        self.feature = None
        native = draw(self.native,h)
        assert self.stages==[99,66,33,0] and self.feature.shape==(len(h),48,32,64)
        a,b = self.full(ctx[1],h,native,t,self.feature)
        full = a+b
        simple = self.simple(ctx[0],h,native,t,self.feature) if need_simple else None
        return native,simple,full


def identity(case):
    return dict(file=case["file"],condition=case["re"],origin=case["start"])


@torch.inference_mode()
def closed(native, data, seed):
    records = []
    cases = data.cases(400,"dev")
    with Runner(native,seed) as runner:
        # Keep the batch shape of the saved matched rollouts for the reference endpoints.
        for mode in MODES:
            for rows in groups(cases,1):
                truth = data.load(rows,400)
                x = truth[:,:,:20].contiguous()
                ctx = runner.prepare(x)
                h = x
                errors = []
                for t in range(0,400,20):
                    raw,c_simple,c_full = runner.issue(ctx,h,t,mode!="full")
                    if mode=="full":
                        h = (raw+c_full).contiguous()
                    else:
                        h = combine(raw,c_simple,c_full,(mode,))[mode].contiguous()
                    errors.append(h-truth[:,:,20+t:40+t])
                for lo,hi in PERIODS:
                    e = errors[(lo-1)//20:hi//20]
                    records.append(dict(**identity(rows[0]),seed=seed,arm=mode,lo=lo,hi=hi,**components(e)))
            print("closed",seed,mode,len(cases),flush=True)
        assert runner.calls==len(cases)*20*4*len(MODES)
        meta=dict(seed=seed,purpose="closed",data="dev",cases=len(cases),horizon=400,sample_calls=runner.calls,
                  full=runner.full_sha,simple=runner.simple_sha)
    return pd.DataFrame(records),meta


def metrics(pred, truth, base):
    # The counterfactual shift is relative to a full-model release changed only at the indicated window.
    e = pred-truth
    change = pred-base
    dc = change.mean(2,keepdim=True)
    wave = e-e.mean(2,keepdim=True)
    dims = (1,2,3,4)
    return torch.stack((e.square().mean(dims),wave.square().mean(dims),change.square().mean(dims),
                        dc.square().mean(dims), (change*(truth-base)).mean(dims)),1).cpu().numpy()


@torch.inference_mode()
def pulse(native, data, seed, role):
    rows_out = []
    horizon = PULSES[-1]+20*(TAIL+1)
    cases = data.cases(horizon,role,seed)
    if role == "fit":
        # One preset origin per source file is sufficient for this paired intervention.
        selected = {}
        for row in cases:
            selected.setdefault(row["file"],row)
        assert len(selected)==len(data.rows) and set(selected)=={r["file"] for r in cases}
        cases = list(selected.values())
    with Runner(native,seed) as runner:
        for rows in groups(cases,4):
            truth = data.load(rows,horizon)
            x = truth[:,:,:20].contiguous()
            ctx = runner.prepare(x)
            h = x
            snapshots = []
            for t in range(0,horizon,20):
                raw,c_simple,c_full = runner.issue(ctx,h,t,t in PULSES)
                v = (raw+c_full).contiguous()
                snapshots.append((v,raw,c_simple,c_full))
                h = v
            n = len(rows)
            alts = (*tuple(a for a in MODES if a!="full"),"noop")
            repeated = runner.prepare(x.repeat(len(alts),1,1,1,1))
            for when in PULSES:
                j = when//20
                full,raw,c_simple,c_full = snapshots[j]
                branches = combine(raw,c_simple,c_full,alts[:-1])
                branches["noop"] = full
                h = torch.cat(tuple(branches.values())).contiguous()
                for lag in range(TAIL+1):
                    idx = j+lag
                    wanted = truth[:,:,20*(idx+1):20*(idx+2)]
                    base = snapshots[idx][0]
                    if lag:
                        raw,_,c_full = runner.issue(repeated,h,idx*20,False)
                        h = (raw+c_full).contiguous()
                    for mode,p in zip(("full",*alts),(base,*h.split(n))):
                        vals = metrics(p,wanted,base)
                        for episode,value in zip(rows,vals):
                            rows_out.append(dict(**identity(episode),seed=seed,role=role,pulse_at=when,lag=lag,
                                arm=mode,**dict(zip(("mse","within","shift_power","shift_dc","shift_alignment"),value))))
        assert runner.calls==len(cases)*4*(horizon//20+len(PULSES)*len(MODES)*TAIL)
        info=dict(seed=seed,purpose="pulse",data=role,cases=len(cases),horizon=horizon,sample_calls=runner.calls,
                  full=runner.full_sha,simple=runner.simple_sha)
    print("pulses",seed,role,len(cases),flush=True)
    return pd.DataFrame(rows_out),info


def check_reference(data):
    for seed in sorted(data.seed.unique()):
        for mode, reference in (("full","independent"),("simple","matched_simple")):
            base = pd.read_csv(R/f"{name(reference,seed)}_parts.csv.gz")
            new = data[(data.seed==seed)&(data.arm==mode)]
            q = new.merge(base,on=KEYS,validate="one_to_one",suffixes=("","_ref"))
            assert len(q)==len(base)==len(new)
            np.testing.assert_allclose(q.mse,q.mse_ref,rtol=3.e-5,atol=1.e-9)


def closed_summary(data):
    check_reference(data)
    out = []
    for (seed,lo,hi),period in data.groupby(["seed","lo","hi"]):
        fields = ["mse","within","constant","evolving"]
        for arm,group in period.groupby("arm"):
            v = group.groupby(["condition","file"])[fields].mean().groupby(level=0).mean()
            for condition,stat in [("equal_Re",v.mean()),*v.iterrows()]:
                out.append(dict(seed=seed,arm=arm,condition=condition,lo=lo,hi=hi,**stat.to_dict()))
    metrics_by_case = pd.DataFrame(out)
    metrics_by_case.to_csv(R/f"{TAG}_closed_summary.csv",index=False)
    comps = (("full","simple"),("full","full_mean"),("full_wave","simple"),("full","reversed"),("full","opposite"))
    results = []
    for (lo,hi),period in data.groupby(["lo","hi"]):
        for seed in [*sorted(period.seed.unique()),"combined"]:
            q = period if seed=="combined" else period[period.seed.eq(seed)]
            m = q.groupby(["condition","file","arm"]).mse.mean().unstack("arm")
            for candidate,control in comps:
                v = (-m).assign(field_energy=m[control])
                results.append(dict(seed=seed,lo=lo,hi=hi,candidate=candidate,control=control,
                                    **gain_difference(v,candidate,control)))
    pd.DataFrame(results).to_csv(R/f"{TAG}_closed_paired.csv",index=False)


def pulse_summary(data):
    out = []
    keys = ["seed","role","pulse_at","lag","arm"]
    fields = ["mse","within","shift_power","shift_dc","shift_alignment"]
    for key,group in data.groupby(keys):
        v = group.groupby(["condition","file"])[fields].mean().groupby(level=0).mean()
        for c,x in [("equal_Re",v.mean()),*v.iterrows()]:
            out.append(dict(zip(keys,key),condition=c,**x.to_dict()))
    result = pd.DataFrame(out)
    keys = ["seed","role","pulse_at","lag","condition"]
    ref = result[result.arm.eq("full")][keys+["mse","within"]]
    result = result.merge(ref,on=keys,suffixes=("","_full"),validate="many_to_one")
    result["gain_vs_full_pct"] = 100*(1-result.mse/result.mse_full)
    result["wave_gain_vs_full_pct"] = 100*(1-result.within/result.within_full)
    result.to_csv(R/f"{TAG}_pulse_summary.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("closed","pulse"))
    p.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    p.add_argument("--summarize",action="store_true")
    args = p.parse_args()
    if args.summarize:
        rows = pd.read_csv(R/f"{TAG}_{args.mode}_files.csv.gz")
        (closed_summary if args.mode=="closed" else pulse_summary)(rows)
        raise SystemExit
    native = Native()
    results = []
    infos = []
    for seed in args.seeds:
        for role in (("dev",) if args.mode=="closed" else ("dev","fit")):
            dataset = Episodes("dipred",role)
            fn = closed if args.mode=="closed" else pulse
            values,meta = fn(native,dataset,seed) if args.mode=="closed" else fn(native,dataset,seed,role)
            results.append(values)
            infos.append(meta)
    rows = pd.concat(results,ignore_index=True)
    rows.to_csv(R/f"{TAG}_{args.mode}_files.csv.gz",index=False)
    (R/f"{TAG}_{args.mode}_budget.json").write_text(json.dumps(dict(code=sha(Path(__file__)),backbone=sha(CHECKPOINT),
              timesteps=[99,66,33,0],runs=infos),indent=2)+"\n")
    (closed_summary if args.mode=="closed" else pulse_summary)(rows)
