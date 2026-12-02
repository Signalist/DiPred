"""Forecast physical velocities with one frozen DiPred draw in each twenty-frame window."""
import argparse
from pathlib import Path

import numpy as np
import torch

from flow import Native
from long_piv import correction as legacy
from .calibrated_modes import SignedGain, file as gain_file
from .lag_filter import FieldPath
from .refinement_response import Path as Strong, seeds_for
from .single_diffusion import SingleDiffusion

CALIBRATION="speed_lead"
ARMS=("corrected","unordered","initial_only","strong","flat","native","previous_plus","initial_mean","prior",
      "early","opposite","energy","mean_only","wave_only","uncoupled","fixed_gain")


class Forecast:
    def __init__(self,arm="corrected",train_seed=42):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm=arm
        self.cal="fixed" if arm=="fixed_gain" else CALIBRATION
        self.mode={"unordered":"unordered","initial_only":"ordered_prior"}.get(arm,"ordered")
        self.action={"early":"early","opposite":"opposite","energy":"energy","mean_only":"static",
                     "wave_only":"remove_mean","uncoupled":"uncoupled"}.get(arm,"full")
        self.gain=None
        self.center=None
        self.legacy=None
        self.flat=None
        self.sampler=None
        if arm=="initial_mean":
            return
        if arm in ("native","previous_plus"):
            self.sampler=SingleDiffusion()
            if arm=="previous_plus":self.legacy=legacy.load("naca",42)
        elif arm=="flat":
            self.flat=FieldPath("dipred")
            self.sampler=SingleDiffusion(self.flat.system.base)
        elif arm in ("strong","prior"):
            self.center=Strong()
            self.sampler=self.center.native
        else:
            self.gain=SignedGain()
            self.sampler=self.gain.path.native
            self.w=torch.load(gain_file(self.mode,self.cal,train_seed),map_location="cuda")["w"]

    @torch.inference_mode()
    def __call__(self,x,horizon,noise=None,keys=None,observe=None,observe_gain=None):
        if (x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or len(x)==0 or not x.is_cuda or
                x.dtype!=torch.float32 or horizon%20 or not 20<=horizon<=960):
            raise ValueError("expected CUDA float32 [batch,2,20,32,64], horizon 20..960 in complete windows")
        if keys is None:
            keys=[dict(file=str(i),start=0) for i in range(len(x))]
        if len(keys)!=len(x):raise ValueError("one noise-stream identifier per prefix required")
        if self.arm=="initial_mean":
            return x.mean(2,keepdim=True).expand(-1,-1,horizon,-1,-1)
        if self.legacy is not None:self.legacy.begin(x,horizon)
        if self.flat is not None:ref=self.flat.system.bg.memory(x)
        if self.center is not None:
            self.center.begin(x,horizon)
            if self.arm=="prior":
                state=self.center.strong
                return state.background+state.state.transient(0,horizon)
        if self.gain is not None:self.gain.begin(x,horizon,self.mode)
        h=x
        out=[]
        for t in range(0,horizon,20):
            seeds=seeds_for(keys,noise,t)
            if self.gain is not None:
                p,f=self.gain.predict(t,seeds,self.action)
                v=self.gain.release(t,p,f,self.cal,self.w,self.action,observe_gain)
            elif self.center is not None:
                v=self.center.issue(t,"strong",seeds=seeds)[0]
            else:
                b,_=self.sampler.draw(h,seeds)
                v=b
                if self.legacy is not None:
                    v=self.legacy.issue(b,h,t,"plus")
                elif self.flat is not None:
                    bg=self.flat.system.center(x,h,b,ref,t)
                    v=b+self.flat.flat(x,h,b,t,ref,bg-b)
            if observe is not None:
                observe(t,h,v)
            out.append(v)
            h=v.contiguous()
        return torch.cat(out,2)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--horizon",type=int,default=200)
    parser.add_argument("--method",choices=ARMS,default="corrected")
    parser.add_argument("--noise-seed",type=int,help="one Gaussian trajectory per sample; default is the original zero-noise path")
    args=parser.parse_args()
    a=np.load(args.prefix,allow_pickle=False)
    if a.ndim!=5 or a.shape[1:]!=(2,20,32,64) or not np.issubdtype(a.dtype,np.floating) or not np.isfinite(a).all():
        parser.error("a finite physical-velocity array [batch,2,20,32,64] is required")
    if args.output.resolve()==args.prefix.resolve():
        parser.error("output must be distinct from the observed prefix")
    result=Forecast(args.method)(torch.from_numpy(a).cuda().float(),args.horizon,args.noise_seed)
    if not torch.isfinite(result).all():raise FloatingPointError("nonfinite forecast")
    with args.output.open("wb") as f:
        np.save(f,result.cpu().numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
