"""One lawful observed prefix to one 20-frame prediction with the trained readout."""
import argparse
from pathlib import Path

import numpy as np
import torch

from direction_data import HERE,device,features_from,physical
from cadence_data import AMP,Context,Issue,acquire,UNIT,unpack,q_patch,refill
from signed_net import Innovation
from reflection_alignment import ReflectionInnovation
from alignment_inputs import DIRECTION

class SignedIssue:
    def __init__(self,checkpoint):
        device()
        st=torch.load(checkpoint,map_location="cpu")
        self.arm=st["training_role"]
        self.d=DIRECTION.get(self.arm,0)
        self.c=Context(history_only=self.d==1)
        self.native=None if self.d==1 else Issue("strong")
        readout=ReflectionInnovation if st.get("issue_operator")=="reflection" else Innovation
        self.net=readout(st["width"],self.arm).cuda().eval()
        self.net.load_state_dict(st["weight"])
        self.denoises=None

    def pure_history(self,x):
        z=self.c.library(x)
        support,views=self.c.history_features.caches(x,z,x)
        hist,h,scale,prior=views["history"]
        hist,mem,hist_issue=hist.float(),support.float(),h.float()
        with torch.autocast(device_type="cuda",dtype=AMP):
            prev=self.c.history(hist,mem,hist_issue,prior,scale)
            patch=q_patch(x,x,prev,scale).float()
            H=self.c.strong_history(hist,mem,refill(hist_issue,patch,history=True),prev,scale,None)
        refs=dict(fixed_H=H,older_H=prev,fforma6=z[:,:,0],empirical=z[:,:,1],
                  persistence=x[:,:,-1:].expand_as(x),past_mean=x.mean(2,True).expand_as(x),
                  native=H,strong_direct=H,prior_final=H)
        return support,refs

    @torch.inference_mode()
    def __call__(self,x):
        if x.ndim==4:
            x=x[None]
        if x.shape[1:]!=(2,20,32,64) or not torch.isfinite(x).all():
            raise ValueError("Expected finite [N,2,20,32,64] physical velocity")
        x=x.contiguous()
        if self.native is None:
            self.denoises=0
            support,refs=self.pure_history(x)
        else:
            b,f,_,self.denoises=acquire(self.native.native,x)
            assert self.denoises==4*len(x)
            v=b+UNIT*unpack(self.native.direct((f-self.native.norm["mean"])/self.native.norm["scale"])[0])
            ctx,refs=self.c(x,b,v,benchmarks=False)
            support=ctx["support"]
        z=features_from(x,support.float(),refs)
        cond=[z[k][:,self.d].half().float() for k in ("mag","odd","u")]
        return physical(z["h"]+self.net(*cond,z["unit"]))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("history",type=Path)
    p.add_argument("forecast",type=Path)
    p.add_argument("checkpoint",type=Path)
    a=p.parse_args()
    x=torch.as_tensor(np.load(a.history,allow_pickle=False),device="cuda",dtype=torch.float32)
    np.save(a.forecast,SignedIssue(a.checkpoint)(x).cpu().numpy())
