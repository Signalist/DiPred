"""One original DiPred trajectory or genuinely X-only physical issue."""
import argparse

import numpy as np
import torch

from stage_data import HERE,device,AMP,packets,q_patch,refill,history_endpoint
from stage_model import StageField,ARMS
from differential_data import FrozenContexts,output_cues
from issue import Issue
from issued import Library
from state_data import acquire,unpack,UNIT

class NativeStageIssue:
    def __init__(self,arm="stage",seed=42,budget=900,additive=False):
        device()
        self.arm=arm
        self.final=None
        root=HERE
        if additive:
            from stage_addition import OUT,ARMS as variations,final_endpoint
            if arm not in variations:
                raise ValueError("Additive arm must use an issued native forecast")
            root=OUT
            self.final=final_endpoint()
        ck=torch.load(root/f"{arm}_{seed}_{budget}.pt",map_location="cpu")
        assert (ck["arm"],ck["seed"],ck["budget"])==(arm,seed,budget)
        self.readout=StageField(arm).cuda().eval().requires_grad_(False)
        self.readout.load_state_dict(ck["weight"])
        self.history=history_endpoint()
        self.context=FrozenContexts(("history",))
        self.library=Library(arm=="history")
        self.native=None if arm=="history" else Issue("strong")
        self.calls=None

    @torch.inference_mode()
    def inputs(self,x,z,b,v,f=None):
        support,cues=self.context.caches(x,z,b)
        obs,q,s,prior=cues["history"]
        obs,q,support=obs.float(),q.float(),support.float()
        with torch.autocast(device_type="cuda",dtype=AMP):
            h=self.history(obs,support,q,prior,s)
        if self.arm=="history":
            use=refill(q,q_patch(x,h,h,s).float(),history=True)
            stage=None
        else:
            _,qin,_=output_cues(x,z,b,h)
            use=refill(qin.float(),q_patch(x,v,h,s).float())
            stage=packets(f,self.native.native.std,s).float() if self.arm!="final" else None
            if self.final is not None:
                with torch.autocast(device_type="cuda",dtype=AMP):
                    h=self.final(obs,support,use,h,s,None)
                use=refill(use,q_patch(x,v,h,s).float())
        return obs,support,use,h,s,stage

    @torch.inference_mode()
    def __call__(self,x):
        if x.ndim==4:
            x=x[None]
        if x.shape[1:]!=(2,20,32,64):
            raise ValueError("Physical x must have shape [N,2,20,32,64]")
        x=x.contiguous()
        if self.arm=="history":
            self.calls=0
            f=self.inputs(x,self.library(x),x,x)
        else:
            b,stages,_,self.calls=acquire(self.native.native,x)
            assert self.calls==4*len(x)
            v=b+UNIT*unpack(self.native.direct((stages-self.native.norm["mean"])/self.native.norm["scale"])[0])
            f=self.inputs(x,self.library(x,b,v),b,v,stages)
        with torch.autocast(device_type="cuda",dtype=AMP):
            return self.readout(*f)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed")
    p.add_argument("forecast")
    p.add_argument("--arm",choices=ARMS,default="stage")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=900)
    p.add_argument("--additive",action="store_true")
    a=p.parse_args()
    x=torch.as_tensor(np.load(a.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
    result=NativeStageIssue(a.arm,a.seed,a.steps,additive=a.additive)(x)
    np.save(a.forecast,result.cpu().numpy())
