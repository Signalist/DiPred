"""Run the trained residual head from twenty observed frames and one trajectory."""

import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from build_issue import aux_full, load, short_forecasts
from issue_cylinder_state import TIMES
from issue_hindcast import Issue as FrozenIssue
from kinematics_data import digest
from lead_transition_model import ARMS
from motion_controls import SEEDS
from run_innovations import write
from train_lead_transition import HERE, OUT, Issued, restore
from train_prefix import configure


class Issue:
    def __init__(self,seed=42,arm="edge"):
        if arm not in ARMS:
            raise ValueError(f"unknown lead decoder {arm}")
        self.arm=arm
        self.upstream=FrozenIssue(seed)
        self.bundle=Issued(seed)
        self.model=restore(seed,(arm,))[arm]

    def prepare(self,x,rate):
        if rate not in (1,2):
            raise ValueError("expected registered rate 1 or 2")
        # Frozen spatial features use autograd for a finite-difference proposal.
        with torch.inference_mode(False),torch.enable_grad():
            value=x.clone() if x.is_inference() else x
            return self.upstream.prepare(value,rate)

    @torch.inference_mode()
    def readout(self,x,a,h,b,rate,past=None,aux=None):
        proxy=self.arm=="edge_proxy"
        helper=self.upstream.native.old.helper
        if past is None:
            past=short_forecasts(x,helper).cuda()
        if proxy and aux is None:
            aux=aux_full(x,helper).cuda()
        rates=x.new_full((len(x),),rate)
        f=self.bundle.readout(x,a,h,b,aux,rates,past,proxy)
        key="proxy" if proxy else "current"
        return self.model(f[key],f["tokens"],f["base"],f["history"],self.arm)[0]

    def __call__(self,x,rate):
        return self.readout(x,*self.prepare(x,rate),rate)


def audit(seed,arm):
    m=Issue(seed,arm)
    d,t=load("registered_replay",past_only=True)
    reports=[]
    for r,z in t.groupby("rate"):
        for i in z.index[~z.file.duplicated()][:2]:
            x=d["x"][i:i+1].cuda().contiguous()
            a,h=(d["anchors"][seed][k][i:i+1].cuda() for k in ("A","H"))
            b=d["references"]["native"][i:i+1].cuda()
            aux=d["auxiliary"][i:i+1].cuda()
            past=d["past_issues"][i:i+1].cuda()
            expected=m.readout(x,a,h,b,int(r),past,aux)
            m.readout(x.flip(-2),a,h,b,int(r),past,aux)
            assert torch.equal(expected,m.readout(x,a,h,b,int(r),past,aux))
            torch.cuda.synchronize()
            start=perf_counter()
            with torch.inference_mode():
                actual=m(x,int(r))
            torch.cuda.synchronize()
            elapsed=1000*(perf_counter()-start)
            steps=m.upstream.native.steps
            assert steps==TIMES and m.upstream.history.engine.steps==[]
            delta=expected-actual
            rms=delta.square().mean().sqrt().item()
            assert rms<.001 and delta.abs().max().item()<.006
            reports.append(dict(arm=arm,rate=r,file=t.file.iloc[i],origin=t.origin.iloc[i],total_ms=elapsed,
                                rms=rms,max_abs_diff=delta.abs().max().item(),native_steps=steps))
    out=HERE/f"online_{arm}.csv"
    df=pd.DataFrame(reports)
    df.to_csv(out,index=False)
    write(HERE/f"online_{arm}_receipt.json",dict(code=digest(Path(__file__)),freeze=digest(OUT/str(seed)/"freeze.json"),
          csv=digest(out),windows=len(df),native_denoises=4*len(df),window_reset=True,independent_confirmation_opened=0))
    print(df[["total_ms","rms"]].median().to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    p.add_argument("--arm",choices=ARMS,default="edge")
    args=p.parse_args()
    configure()
    audit(args.seed,args.arm)
