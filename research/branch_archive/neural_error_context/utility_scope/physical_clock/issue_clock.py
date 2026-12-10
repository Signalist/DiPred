"""Issue the trained clock or phase correction from an observed velocity array."""
import argparse

import numpy as np
import torch

from phase_data import project_state,arm_spec
from phase_inputs import CONTEXT_CONTROLS,readout_input
from cadence_data import AMP,Context,Issue,UNIT,acquire,unpack
from causal_state import state_inputs
from clock_data import build
from direction_data import tiles,physical,features_from
from episode_data import Support, observed_stats
from kinematics_data import device,observed
from readout_data import frozen_state
from score_clock import heads
from score_phase import read_heads
from shared_directions import HERE
from strong_center import frozen_center
from train_clock import use_motion_axis,use_motion_coeff


class ClockIssue:
    def __init__(self,method,scope,seed,arm):
        device()
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=True
        self.issue=Issue("strong")
        self.context=Context()
        self.history=frozen_center()
        self.retained=frozen_state()
        self.support=Support()
        self.method=method
        self.arm=arm
        folder=HERE/(f"fit_{scope}_{seed}" if method=="clock" else f"phase_{scope}_{seed}")
        loader=heads if method=="clock" else read_heads
        self.net=loader(folder,(arm,))[0][arm]
        self.native_calls=0

    @torch.inference_mode()
    def __call__(self,x):
        if x.ndim==4:
            x=x[None]
        if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite [N,2,20,32,64] physical velocity")
        x=x.contiguous()
        b,f,_,self.native_calls=acquire(self.issue.native,x)
        assert self.native_calls==4*len(x)
        direct=b+UNIT*unpack(self.issue.direct((f-self.issue.norm["mean"])/self.issue.norm["scale"])[0])
        p,refs=self.context(x,b,direct,benchmarks=True)
        keys=("hist","support","history_issue","center","scale")
        with torch.autocast(device_type="cuda",dtype=AMP):
            h=tiles(self.history(*[p[k].float() for k in keys],None))
        inp=features_from(x,p["support"].float(),refs)
        for key in ("mag","odd","u"):
            inp[key]=inp[key].half()
        center=h+self.retained(*state_inputs(inp,slice(None),"state_carry"))
        library={k:tiles(v) for k,v in refs.items()}
        t=observed_stats(x,self.support)["cross"].reshape(len(x),6,4,4,8,4)
        cross=t.mean(2).movedim(1,3).reshape(len(x),4,8,24)
        if self.method=="phase":
            shapes,_,normal,pure,knots=project_state(x,h,center,library,cross)
            axis,mode=arm_spec("center_full" if self.arm in CONTEXT_CONTROLS else self.arm)
            f=readout_input(normal if mode=="full" else pure,self.arm)
            u,v=shapes[axis]
            w=knots[None].expand(len(x),-1,-1,-1,-1)
        else:
            m,persist,_,_=observed(x)
            u,frame,motion,knots,clock,f,_=build(tiles(x),center,h,library,cross,
                                                  torch.cat((m,persist),-1))
            v=motion if use_motion_axis(self.arm) else frame
            w=clock if use_motion_coeff(self.arm) else knots[None].expand(len(x),-1,-1,-1,-1)
        a=self.net(f,inp["unit"][:,0],w)
        return physical(center+a[...,0,None]*u+a[...,1,None]*v)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed")
    p.add_argument("forecast")
    p.add_argument("--method",choices=("clock","phase"),default="clock")
    p.add_argument("--arm")
    p.add_argument("--scope",choices=("all","cylinder_low","cylinder_high"),default="cylinder_high")
    p.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    a=p.parse_args()
    arm=a.arm or ("motion_both" if a.method=="clock" else "center_full")
    x=torch.as_tensor(np.load(a.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
    issued=ClockIssue(a.method,a.scope,a.seed,arm)(x)
    np.save(a.forecast,issued.cpu().numpy())
