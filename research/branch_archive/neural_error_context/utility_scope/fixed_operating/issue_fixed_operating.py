"""Issue a checked 20-frame forecast from a real 20-frame velocity history."""
import argparse

import numpy as np
import torch

from operating_data import HERE,ARMS,Components
from fit_operating import Readout
from issued import Library
from issue import Issue
from fit_state import device
from state_data import acquire,UNIT,unpack

class FixedOperatingIssue:
    def __init__(self,arm="unsigned",seed=42,budget=900):
        device()
        self.arm = arm
        saved = torch.load(HERE/f"{arm}_{seed}_{budget}.pt",map_location="cpu")
        if (saved["arm"],saved["seed"],saved["budget"]) != (arm,seed,budget):
            raise ValueError("Unexpected checkpoint identity")
        self.net = Readout().cuda().eval().requires_grad_(False)
        self.net.load_state_dict(saved["weights"])
        self.mean = saved["center"].cuda()
        self.std = saved["scale"].cuda()
        self.components = Components()
        self.library = Library(arm=="history")
        self.native = None if arm=="history" else Issue("strong")
        self.calls = None

    @torch.inference_mode()
    def from_fields(self,x,fields,native):
        base,ds,cues,*_ = self.components.causal(x,fields,native)
        coeff = self.net(((cues[self.arm]-self.mean)/self.std).clamp(-8,8))
        d = ds["history" if self.arm=="history" else "native"]
        return base+coeff[:,None,None,None,None]*d

    @torch.inference_mode()
    def __call__(self,x):
        if x.ndim==4:
            x=x[None]
        if x.shape[1:]!=(2,20,32,64):
            raise ValueError("Expected physical input [N,2,20,32,64]")
        if self.native is None:
            self.calls=0
            b=x
            fields=self.library(x)
        else:
            b,f,_,self.calls=acquire(self.native.native,x.contiguous())
            assert self.calls==4*len(x)
            direct=self.native.direct((f-self.native.norm["mean"])/self.native.norm["scale"])[0]
            fields=self.library(x,b,b+UNIT*unpack(direct))
        return self.from_fields(x,fields,b)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("observed")
    a.add_argument("out")
    a.add_argument("--arm",choices=ARMS,default="unsigned")
    a.add_argument("--seed",type=int,default=42)
    a.add_argument("--budget",type=int,default=900)
    args=a.parse_args()
    x=torch.as_tensor(np.load(args.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
    result=FixedOperatingIssue(args.arm,args.seed,args.budget)(x)
    np.save(args.out,result.cpu().numpy())

if __name__=="__main__":
    main()
