"""Run one frozen-anchor neural addition from the observed 20-frame physical velocity."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cadence_data import Context, Issue
from episode_data import Support
from fit_state import restored
from fit_frozen import HERE, OUT, LocalCoefficient, physical, prepare
from flow import configure
from frozen_inputs import ANCHORS, ARMS, HISTORY, HISTORY_ARM
from frozen_inputs import context_fields, direction_descriptor, expansion, history_features, load_activity, shifted
from history_basis import XOnlyCenter, native_defaults
from issue_tangent_readout import TangentIssue
from kinematics_data import device, digest, physical as history_physical
from latent_tangent_probe import generator
from projected_phase import short_issues
from signed_transition import relative_steps
from state_data import OUT as STATE_OUT, UNIT, acquire, unpack


class FrozenResidualIssue:
    def __init__(self,anchor,arm,root=OUT,seed=42):
        if not ((anchor in ANCHORS and arm in ARMS) or (anchor==HISTORY and arm==HISTORY_ARM)):
            raise ValueError("invalid scored anchor and correction")
        device()
        self.anchor=anchor
        self.arm=arm
        self.native=None
        self.denoises=0
        self.history=XOnlyCenter()
        self.helper=Support()
        if arm!=HISTORY_ARM:
            self.issue=Issue("strong")
            self.native=self.issue.native
            self.context=Context()
            self.simple=restored("simple_fit",42) if anchor=="simple_refit" else None
            if self.simple is not None:
                norm=json.loads((STATE_OUT/"cache.json").read_text())["normalization"]
                self.simple_mean=torch.as_tensor(norm["mean"],device="cuda").reshape(1,2,1,1,1)
                self.simple_std=torch.as_tensor(norm["std"],device="cuda").reshape(1,2,1,1,1)
        path=root/str(seed)
        rec=json.loads((path/"receipt.json").read_text())
        i="__".join((anchor,arm))
        p=path/f"{i}.pt"
        info=rec["models"][i]
        assert info["weights"]==digest(p)
        assert rec["code"]==digest(HERE/"fit_frozen.py")
        self.model=LocalCoefficient(info["features"]).cuda().eval()
        self.model.load_state_dict(torch.load(p,map_location="cpu"))
        self.constant=info["train_constant"]

    @torch.no_grad()
    def prepare(self,x):
        e=short_issues(x,self.helper)
        if self.arm==HISTORY_ARM:
            native_defaults()
            h,_,library,_=self.history(x)
            frozen=history_physical(h)
            ff,emp=(history_physical(library[k]) for k in ("fforma6","empirical"))
            f,d=history_features(x,frozen,emp,ff,e)
            self.denoises=0
            return frozen,f,d
        configure()
        if self.arm=="deterministic":
            b,trace,_,self.denoises=acquire(self.native,x)
            direction=relative_steps(b,x[:,:,-1:])
        else:
            initial=generator(x) if self.arm=="normal" else expansion(e)
            b,direction,trace=TangentIssue.tangent_trace(self,x,initial)
            if self.arm=="shifted":
                direction=shifted(direction)
        n=self.issue.norm
        strong=b+UNIT*unpack(self.issue.direct((trace-n["mean"])/n["scale"])[0])
        _,q=self.context(x,b,strong,benchmarks=True)
        if self.anchor=="simple_refit":
            mean,std=self.simple_mean,self.simple_std
            anchor=b+UNIT*self.simple.encoder((x-mean)/std,(b-mean)/std)
        else:
            anchor=q["prior_final"]
        h,*_=self.history(x)
        h=history_physical(h)
        f,d=direction_descriptor(direction,*context_fields(x,anchor,b,h,q["ordinary_logit"],e))
        assert self.denoises==4*len(x)
        return anchor,f,d

    @torch.no_grad()
    def __call__(self,observed):
        x=observed[None] if observed.ndim==4 else observed
        if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite physical velocity [N,2,20,32,64]")
        p,f,d=self.prepare(x.contiguous())
        return p+physical(self.model(f),d)


@torch.no_grad()
def audit(seed):
    values=[]
    selected=(("simple_refit","conditioned"),("prior_final","conditioned"),(HISTORY,HISTORY_ARM))
    data,index,identity=load_activity("development")
    cached=None
    for name,arm in selected:
        net=FrozenResidualIssue(name,arm,seed=seed)
        if cached is None:
            configure()
            cached,_=prepare(data,index,identity,True,net.helper,net.native)
        prepared=cached[(name,arm)]
        for domain,g in index.groupby("domain"):
            ix=g.index.to_numpy()[:3]
            x,y=data["x"][ix],data["y"][ix]
            expected=data[name][ix]
            fbase,f,d=net.prepare(x)
            result=fbase+physical(net.model(f),d)
            is_native=arm!=HISTORY_ARM
            expected_calls=4 if is_native else 0
            assert net.denoises==expected_calls*len(ix)
            assert (net.native is None)==(not is_native)
            anchor_drift=float((expected-fbase).abs().max())
            cached_term=physical(net.model(prepared["f"][ix]),prepared["dir"][ix])
            neural_drift=float((result-expected-cached_term).abs().max())
            risk_drift=abs(float((result-y).square().mean()/((expected+cached_term-y).square().mean()))-1)
            assert max(anchor_drift,neural_drift)<.008 and risk_drift<.008,(name,arm,domain,anchor_drift,neural_drift,risk_drift)
            times=[]
            for step in range(4):
                torch.cuda.synchronize()
                start=time.monotonic()
                p=net(x[:1])
                torch.cuda.synchronize()
                if step:
                    times.append((time.monotonic()-start)*1000)
                assert net.denoises==expected_calls and p.shape==(1,2,20,32,64)
            values.append(dict(anchor=name,arm=arm,domain=domain,cases=len(ix),denoises=expected_calls,
                               anchor_drift=anchor_drift,neural_drift=neural_drift,
                               mse_drift=risk_drift,median_a100_ms=np.median(times)))
    folder=OUT/str(seed)
    ref=pd.DataFrame(values)
    ref.to_csv(folder/"online.csv",index=False)
    r=dict(code=digest(Path(__file__)),cases=int(ref.cases.sum()),only_input="observed_physical_velocity_20",
           applied_terms="anchor_plus_rank_one_tangent_or_history",confirmation_opened=0)
    (folder/"online.json").write_text(json.dumps(r,indent=2)+"\n")
    print("Observed-only single native and zero-native history entries replayed on",r["cases"],"real windows.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit",action="store_true")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("anchor",choices=(*ANCHORS,HISTORY),nargs="?")
    p.add_argument("arm",choices=(*ARMS,HISTORY_ARM),nargs="?")
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("forecast",type=Path,nargs="?")
    z=p.parse_args()
    if z.audit:
        audit(z.seed)
    elif z.anchor is None or z.arm is None or z.observed is None or z.forecast is None:
        p.error("provide an anchor, arm and two array files, or --audit")
    else:
        data=torch.as_tensor(np.load(z.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
        pred=FrozenResidualIssue(z.anchor,z.arm,seed=z.seed)(data)
        np.save(z.forecast,pred.cpu().numpy())
