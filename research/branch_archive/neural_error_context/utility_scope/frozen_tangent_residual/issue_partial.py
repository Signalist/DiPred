"""Issue a partial-trajectory tangent correction through the original four calls."""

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
from frozen_inputs import load_activity
from kinematics_data import device, digest
from latent_tangent_probe import STEPS
from learned_perturbation import ANCHOR
from partial_issue import ARMS, HERE, OUT, StageProposal, stage_map
from projected_phase import short_issues
from state_data import Native, OUT as STATE_OUT, UNIT


class StageIssue:
    def __init__(self,arm,seed=42):
        device()
        self.arm=arm
        self.helper=Support()
        self.native=Native()
        self.simple=restored("simple_fit",42)
        normalized=json.loads((STATE_OUT/"cache.json").read_text())["normalization"]
        self.mean=torch.as_tensor(normalized["mean"],device="cuda").view(1,2,1,1,1)
        self.std=torch.as_tensor(normalized["std"],device="cuda").view(1,2,1,1,1)
        p=OUT/str(seed)
        manifest=json.loads((p/"receipt.json").read_text())
        path=p/f"{arm}.pt"
        assert manifest["code"]==digest(HERE/"partial_issue.py")
        assert manifest["models"][arm]["weights"]==digest(path)
        self.net=StageProposal().cuda().eval()
        self.net.load_state_dict(torch.load(path,map_location="cpu"))
        self.calls=0

    @torch.no_grad()
    def components(self,observed):
        x=observed[None] if observed.ndim==4 else observed
        if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite physical velocity [N,2,20,32,64]")
        x=x.contiguous()
        e=short_issues(x,self.helper)
        configure()
        steps=[]
        hook=self.native.net.net.register_forward_pre_hook(lambda _m,a:steps.append(int(a[1][0])))
        try:
            v,b=stage_map(self.arm,self.net,self.native,x,e)
        finally:
            hook.remove()
        assert tuple(steps)==STEPS
        self.calls=len(steps)*len(x)
        return b+UNIT*self.simple.encoder((x-self.mean)/self.std,(b-self.mean)/self.std),v

    @torch.no_grad()
    def __call__(self,x):
        v,d=self.components(x)
        return v+d


@torch.no_grad()
def audit(seed):
    raw,index,_=load_activity("development")
    out=[]
    for arm in ("stage_tangent","direct_stage"):
        run=StageIssue(arm,seed)
        for domain,g in index.groupby("domain"):
            ids=g.index.to_numpy()[:3]
            x,y=raw["x"][ids],raw["y"][ids]
            fixed=raw[ANCHOR][ids]
            v,d=run.components(x)
            error=(v-fixed).abs().max().item()
            mse=abs(float((v+d-y).square().mean()/((fixed+d-y).square().mean()))-1.)
            assert run.calls==4*len(ids) and error<.006 and mse<.006
            times=[]
            for i in range(4):
                torch.cuda.synchronize()
                start=time.monotonic()
                u=run(x[:1])
                torch.cuda.synchronize()
                if i:
                    times.append((time.monotonic()-start)*1000)
                assert u.shape==(1,2,20,32,64) and run.calls==4
            out.append(dict(arm=arm,domain=domain,windows=len(ids),native_each=4,anchor_max_drift=error,
                            mse_drift=mse,median_a100_ms=float(np.median(times))))
    table=pd.DataFrame(out)
    path=OUT/str(seed)
    table.to_csv(path/"online.csv",index=False)
    r=dict(code=digest(Path(__file__)),input="observed_velocity_only",windows=int(table.windows.sum()),
           native_denoises_per_window=4,confirmation_opened=0)
    (path/"online.json").write_text(json.dumps(r,indent=2)+"\n")
    print("Verified real partial-trajectory and same-input direct issues at four native denoises.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("arm",choices=ARMS,nargs="?")
    parser.add_argument("observed",type=Path,nargs="?")
    parser.add_argument("forecast",type=Path,nargs="?")
    a=parser.parse_args()
    if a.audit:
        audit(a.seed)
    elif not(a.arm and a.observed and a.forecast):
        parser.error("provide arm, observed and forecast or use --audit")
    else:
        x=torch.as_tensor(np.load(a.observed,allow_pickle=False),dtype=torch.float32,device="cuda")
        v=StageIssue(a.arm,a.seed)(x)
        np.save(a.forecast,v.cpu().numpy())
