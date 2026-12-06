"""Issue a 20-frame physical forecast from a twenty-frame measured history."""
import argparse

import numpy as np
import torch

from differential_data import HERE,FrozenContexts,device
from field_variants import ALL_ARMS,ANCHOR_ARMS,field
from train_differential import AMP
from issue import Issue
from issued import Library
from state_data import acquire,unpack,UNIT

class DifferentialIssue:
    def __init__(self,arm="potential",seed=42,budget=900):
        device()
        self.arm=arm
        self.history=arm=="history"
        self.key="history" if self.history else "full"
        checkpoint=torch.load(HERE/f"{arm}_{seed}_{budget}.pt",map_location="cpu")
        if (checkpoint["arm"],checkpoint["seed"],checkpoint["budget"])!=(arm,seed,budget):
            raise ValueError("Unexpected checkpoint identity")
        self.model=field(arm).cuda().eval().requires_grad_(False)
        self.model.load_state_dict(checkpoint["weights"])
        scopes=("full","history") if arm in ANCHOR_ARMS else (self.key,)
        self.context=FrozenContexts(scopes)
        self.library=Library(self.history)
        self.native=None if self.history else Issue("strong")
        self.calls=None

    @torch.inference_mode()
    def predict_features(self,memory,fields):
        hist,issue,scale,center=fields
        with torch.autocast(device_type="cuda",dtype=AMP):
            return self.model(hist.float(),memory.float(),issue.float(),center.float(),scale.float())

    @torch.inference_mode()
    def from_fields(self,x,z,b):
        memory,contexts=self.context.caches(x,z,b)
        view=contexts[self.key]
        if self.arm in ANCHOR_ARMS:
            view=(*view[:-1],contexts["history"][-1])
        return self.predict_features(memory,view)

    @torch.inference_mode()
    def __call__(self,x):
        if x.ndim==4:
            x=x[None]
        if x.shape[1:]!=(2,20,32,64):
            raise ValueError("Expected physical velocity [N,2,20,32,64]")
        x=x.contiguous()
        if self.history:
            self.calls=0
            return self.from_fields(x,self.library(x),x)
        b,f,_,self.calls=acquire(self.native.native,x)
        assert self.calls==4*len(x)
        v=b+UNIT*unpack(self.native.direct((f-self.native.norm["mean"])/self.native.norm["scale"])[0])
        return self.from_fields(x,self.library(x,b,v),b)


def main():
    parse=argparse.ArgumentParser(description=__doc__)
    parse.add_argument("observed")
    parse.add_argument("forecast")
    parse.add_argument("--arm",choices=ALL_ARMS,default="potential")
    parse.add_argument("--seed",type=int,default=42)
    parse.add_argument("--budget",type=int,default=900)
    arg=parse.parse_args()
    inp=torch.as_tensor(np.load(arg.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
    result=DifferentialIssue(arg.arm,arg.seed,arg.budget)(inp)
    np.save(arg.forecast,result.cpu().numpy())

if __name__=="__main__":
    main()
