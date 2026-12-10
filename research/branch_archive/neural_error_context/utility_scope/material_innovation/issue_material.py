"""Run the material-state point corrector from a physical observation window."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from episode_data import Support
from error_transfer.local_pulse_credit import Trajectory
from error_transfer.reflected_residual_training import Reference
from fit_material import base_key, inputs, model_from, output, set_device
from fit_state import restored
from flow import configure
from frozen_inputs import load_activity
from history_basis import XOnlyCenter, native_defaults
from kinematics_data import digest, physical
from material import ARMS, HERE, HISTORY, HISTORY_ARMS, OUT, raw_fields
from projected_phase import short_issues
from state_data import Native, OUT as STATE_OUT, UNIT


class Issue:
    def __init__(self,arm, seed=42,root=OUT):
        self.arm=arm
        self.history=XOnlyCenter()
        self.helper=Support()
        path=root/str(seed)
        rec=json.loads((path/"receipt.json").read_text())
        checkpoint=str(rec["checkpoints"][-1])
        file=path/f"{arm}_{checkpoint}.pt"
        assert rec["model"]==digest(HERE/"material.py")
        assert rec["training"][arm]["weights"][checkpoint]==digest(file)
        self.net=model_from(file)
        self.native=None
        self.calls=0
        self.steps=()
        if arm!="history_standalone":
            self.native=Native()
            self.simple=restored("simple_fit",42)
            normal=json.loads((STATE_OUT/"cache.json").read_text())["normalization"]
            self.mean=torch.as_tensor(normal["mean"],device="cuda").reshape(1,2,1,1,1)
            self.std=torch.as_tensor(normal["std"],device="cuda").reshape(1,2,1,1,1)

    @torch.inference_mode()
    def parts(self,x):
        if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite physical velocity in [N,2,20,32,64]")
        x=x.contiguous()
        native_defaults()
        h,_,history,_=self.history(x)
        h=physical(h)
        proxy=physical(history["empirical"]) if self.arm in HISTORY_ARMS else None
        support=short_issues(x,self.helper)
        b=None
        if self.native is None:
            self.calls=0
            self.steps=()
            center=h
        else:
            configure()
            steps=[]
            hook=self.native.net.net.register_forward_pre_hook(lambda _,args:steps.append(int(args[1][0])))
            try:
                with Trajectory(self.native) as trace:
                    b,_=trace.issue(Reference(None),None,x,0)
                    self.calls=trace.calls
            finally:
                hook.remove()
            self.steps=tuple(steps)
            assert self.steps==(99,66,33,0) and self.calls==4*len(x)
            center=b+UNIT*self.simple.encoder((x-self.mean)/self.std,(b-self.mean)/self.std)
        native_defaults()
        f=raw_fields(self.arm,x,b,h,proxy,support)
        d,_,_=output(self.net,f,self.arm)
        return center,d,b,h,proxy

    @torch.inference_mode()
    def __call__(self,obs):
        single=obs.ndim==4
        center,d,*_=self.parts(obs[None] if single else obs)
        y=center+d
        return y[0] if single else y


@torch.inference_mode()
def audit(seed,root):
    data,index,identity=load_activity("development")
    helper=Support()
    fields=[]
    for arm in ("native_material","native_parallel","history_material","history_standalone"):
        engine=Issue(arm,seed,root)
        for domain,g in index.groupby("domain"):
            i=g[g.stratum.eq("transition")].index.to_numpy()[:3]
            test = dict(data,support=short_issues(data["x"],helper))
            tr=inputs(test,i,arm)
            expected,*_=output(engine.net,tr,arm)
            truth=data["y"][i]
            point=data[base_key(arm)][i]
            center,d,b,h,proxy=engine.parts(data["x"][i])
            fixed=(center-point).abs().max().item()
            native_error=None if b is None else (b-data["native"][i]).abs().max().item()
            prior=(h-data[HISTORY][i]).abs().max().item()
            control=None if proxy is None else (proxy-data["empirical"][i]).abs().max().item()
            residual=(d-expected).abs().max().item()
            a=(point+expected-truth).square().mean()
            obs=(center+d-truth).square().mean()
            drift=abs(float(obs/a)-1)
            m=0 if arm=="history_standalone" else 4
            assert engine.calls==m*len(i) and fixed<.004 and drift<.012,(arm,domain,fixed,prior,control,residual,drift)
            timing=[]
            for k in range(4):
                torch.cuda.synchronize()
                start=time.perf_counter()
                live=engine(data["x"][i[:1]])
                torch.cuda.synchronize()
                if k:
                    timing.append(1e3*(time.perf_counter()-start))
                assert live.shape==(1,2,20,32,64) and live.isfinite().all() and engine.calls==m
            fields.append(dict(arm=arm,domain=domain,windows=len(i),native_calls_each=m,steps=list(engine.steps),
                               fixed_error=fixed,native_point_error=native_error,strong_history_error=prior,
                               auxiliary_history_error=control,residual_error=residual,mse_drift=drift,
                               median_a100_ms=float(np.median(timing))))
    out=root/str(seed)
    table=pd.DataFrame(fields)
    table.to_csv(out/"online.csv",index=False)
    rec=dict(code=digest(Path(__file__)),activity_cache=identity,number_of_windows=int(table.windows.sum()),
             withheld_truth_on_inference_path=False,confirmed_files_opened=0)
    (out/"online.json").write_text(json.dumps(rec,indent=2)+"\n")
    print("Verified real one-issue and X-only output on",rec["number_of_windows"],"cases.",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=OUT)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--audit",action="store_true")
    p.add_argument("arm",choices=ARMS,nargs="?")
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("forecast",type=Path,nargs="?")
    a=p.parse_args()
    set_device()
    if a.audit:
        audit(a.seed,a.root)
        return
    if not (a.arm and a.observed and a.forecast):
        p.error("supply a model, observed .npy and output .npy")
    x=torch.as_tensor(np.load(a.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
    prediction=Issue(a.arm,a.seed,a.root)(x)
    np.save(a.forecast,prediction.cpu().numpy())


if __name__=="__main__":
    main()
