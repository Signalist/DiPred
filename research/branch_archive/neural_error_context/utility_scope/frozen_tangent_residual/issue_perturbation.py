"""Observed-only issue of a learned latent perturbation, or the matched controls."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from episode_data import Support
from fit_state import restored
from flow import configure
from frozen_inputs import HISTORY, load_activity
from history_basis import XOnlyCenter, native_defaults
from kinematics_data import device, digest, physical
from latent_tangent_probe import STEPS
from learned_perturbation import ANCHOR, ARMS, HERE, OUT, Proposal, phys
from projected_phase import short_issues
from state_data import Native, OUT as STATE_OUT, UNIT


class LearnedIssue:
    def __init__(self,arm,seed=42):
        device()
        self.arm=arm
        self.support=Support()
        self.history=None
        self.native=None
        self.calls=0
        if arm == "no_native_direct":
            self.history=XOnlyCenter()
        else:
            self.native=Native()
            self.simple=restored("simple_fit",42)
            norm=json.loads((STATE_OUT/"cache.json").read_text())["normalization"]
            self.mean=torch.as_tensor(norm["mean"],device="cuda").reshape(1,2,1,1,1)
            self.std=torch.as_tensor(norm["std"],device="cuda").reshape(1,2,1,1,1)
        r=OUT/str(seed)
        self.net=Proposal().cuda().eval()
        p=r/f"{arm}.pt"
        meta=json.loads((r/"receipt.json").read_text())
        assert meta["code"]==digest(HERE/"learned_perturbation.py") and meta["models"][arm]["weights"]==digest(p)
        self.net.load_state_dict(torch.load(p,map_location="cpu"))

    @torch.no_grad()
    def components(self,observed):
        x=observed[None] if observed.ndim==4 else observed
        if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite physical velocity [N,2,20,32,64]")
        x=x.contiguous()
        e=short_issues(x,self.support)
        if self.native is None:
            native_defaults()
            delta,_=phys(self.arm,self.net,x,e)
            base=physical(self.history(x)[0])
            self.calls=0
        else:
            configure()
            stages=[]
            token=self.native.net.net.register_forward_pre_hook(lambda _n,args:stages.append(int(args[1][0])))
            try:
                delta,b=phys(self.arm,self.net,x,e,self.native)
                if b is None:
                    b=self.native(x)
            finally:
                token.remove()
            assert tuple(stages)==STEPS
            self.calls=4*len(x)
            base=b+UNIT*self.simple.encoder((x-self.mean)/self.std,(b-self.mean)/self.std)
        return base,delta

    @torch.no_grad()
    def __call__(self,observed):
        base,delta=self.components(observed)
        return base+delta


@torch.no_grad()
def audit(seed):
    pool,index,_=load_activity("development")
    results=[]
    for variant in ("learned_tangent","matched_direct","no_native_direct"):
        run=LearnedIssue(variant,seed)
        for domain,group in index.groupby("domain"):
            ids=group.index.to_numpy()[:3]
            x,y=pool["x"][ids],pool["y"][ids]
            ref=pool[HISTORY if variant=="no_native_direct" else ANCHOR][ids]
            expected=0 if variant=="no_native_direct" else 4
            anchor,d=run.components(x)
            assert run.calls==expected*len(x) and (run.native is None)==(expected==0)
            relative=abs(float((anchor+d-y).square().mean()/(ref+d-y).square().mean())-1)
            drift=(anchor-ref).abs().max().item()
            assert relative<.004 and drift<.006,(variant,domain,relative,drift)
            measures=[]
            for k in range(4):
                torch.cuda.synchronize()
                before=time.monotonic()
                f=run(x[:1])
                torch.cuda.synchronize()
                assert f.shape==(1,2,20,32,64) and run.calls==expected
                if k:
                    measures.append((time.monotonic()-before)*1000)
            results.append(dict(arm=variant,domain=domain,windows=len(ids),native_denoises_each=expected,
                                base_anchor_max_abs=drift,relative_mse_drift=relative,full_a100_ms=float(np.median(measures))))
    r=OUT/str(seed)
    t=pd.DataFrame(results)
    t.to_csv(r/"online.csv",index=False)
    record=dict(code=digest(Path(__file__)),windows=int(t.windows.sum()),only_input="current_observed_velocity",
                native_each=dict(learned_tangent=4,matched_direct=4,no_native_direct=0),confirmation_opened=0)
    (r/"online.json").write_text(json.dumps(record,indent=2)+"\n")
    print("Verified learned tangent and matched direct at four original steps, X-only at zero.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--audit",action="store_true")
    p.add_argument("arm",choices=ARMS,nargs="?")
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("forecast",type=Path,nargs="?")
    cfg=p.parse_args()
    if cfg.audit:
        audit(cfg.seed)
    elif not(cfg.arm and cfg.observed and cfg.forecast):
        p.error("provide an arm, observed.npy and forecast.npy or use --audit")
    else:
        a=torch.as_tensor(np.load(cfg.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
        f=LearnedIssue(cfg.arm,seed=cfg.seed)(a)
        np.save(cfg.forecast,f.cpu().numpy())
