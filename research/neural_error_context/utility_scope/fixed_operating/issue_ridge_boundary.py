"""Replay a fitted stationary/dynamic addition to the ordinary ridge forecast."""
import argparse

import numpy as np
import torch

from operating_data import device
from ridge_boundary import ROOT,ARMS,RidgeParts,ReadoutTwo
from state_data import UNIT,unpack,acquire
from issued import Library
from issue import Issue

class RidgeIssue:
    def __init__(self,arm="split_signed",budget=900):
        device()
        self.arm=arm
        p=ROOT/f"{arm}_42_{budget}.pt"
        saved=torch.load(p,map_location="cpu")
        if (saved["arm"],saved["budget"])!=(arm,budget):
            raise ValueError("Unexpected checkpoint identity")
        self.net=ReadoutTwo(arm).cuda().eval().requires_grad_(False)
        self.net.load_state_dict(saved["model"])
        self.mu=saved["mean"].cuda()
        self.sd=saved["std"].cuda()
        self.parts=RidgeParts()
        self.library=Library()
        self.backbone=Issue("strong")
        self.calls=None

    @torch.inference_mode()
    def from_fields(self,x,z,b):
        base,dirs,f,_=self.parts.causal_parts(x,z,b)
        c=self.net(((f[:,ARMS.index(self.arm)]-self.mu)/self.sd).clamp(-8,8))
        s,d=dirs["history" if self.arm=="split_history" else "native"]
        return base+c[:,0,None,None,None,None]*s+c[:,1,None,None,None,None]*d

    @torch.inference_mode()
    def __call__(self,x):
        if x.ndim==4:
            x=x[None]
        if x.shape[1:]!=(2,20,32,64):
            raise ValueError("Expected physical input [N,2,20,32,64]")
        b,f,_,self.calls=acquire(self.backbone.native,x.contiguous())
        assert self.calls==4*len(x)
        v=b+UNIT*unpack(self.backbone.direct((f-self.backbone.norm["mean"])/self.backbone.norm["scale"])[0])
        return self.from_fields(x,self.library(x,b,v),b)

def main():
    parse=argparse.ArgumentParser(description=__doc__)
    parse.add_argument("observed")
    parse.add_argument("forecast")
    parse.add_argument("--arm",choices=ARMS,default="split_signed")
    args=parse.parse_args()
    x=torch.as_tensor(np.load(args.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
    np.save(args.forecast,RidgeIssue(args.arm)(x).cpu().numpy())

if __name__=="__main__":
    main()
