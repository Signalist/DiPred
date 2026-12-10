"""Issue one measured window, with no partner lookup even for a paired-trained model."""
import argparse

import numpy as np
import torch

from cadence_data import HERE,AMP,Context,Issue,acquire,unpack,UNIT,device
from fit_cadence import ARMS
from stage_model import StageField

class CadenceIssue:
    def __init__(self,arm="paired",seed=42,steps=900):
        device()
        self.arm=arm
        self.history=arm=="history"
        self.context=Context(history_only=self.history)
        self.model=StageField("history" if self.history else "final").cuda().eval().requires_grad_(False)
        c=torch.load(HERE/f"{arm}_{seed}_{steps}.pt",map_location="cpu")
        assert (c["arm"],c["seed"],c["budget"])==(arm,seed,steps)
        self.model.load_state_dict(c["weights"])
        self.native=None if self.history else Issue("strong")
        self.calls=None

    @torch.inference_mode()
    def __call__(self,x):
        if x.ndim==4:
            x=x[None]
        if x.shape[1:]!=(2,20,32,64):
            raise ValueError("Physical x must be [N,2,20,32,64]")
        x=x.contiguous()
        if self.history:
            b=v=x
            self.calls=0
        else:
            b,f,_,self.calls=acquire(self.native.native,x)
            assert self.calls==4*len(x)
            v=b+UNIT*unpack(self.native.direct((f-self.native.norm["mean"])/self.native.norm["scale"])[0])
        fields,_=self.context(x,b,v,benchmarks=False)
        q="history_issue" if self.history else "issue"
        keys=("hist","support",q,"center","scale")
        with torch.autocast(device_type="cuda",dtype=AMP):
            return self.model(*[fields[k].float() for k in keys],None)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed")
    p.add_argument("forecast")
    p.add_argument("--arm",choices=ARMS,default="paired")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=900)
    a=p.parse_args()
    values=torch.as_tensor(np.load(a.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
    pred=CadenceIssue(a.arm,a.seed,a.steps)(values)
    np.save(a.forecast,pred.cpu().numpy())
