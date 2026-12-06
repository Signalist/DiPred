"""Issue the measured residual corrector from a physical observation window."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from episode_data import Support
from error_transfer.local_pulse_credit import Trajectory
from error_transfer.reflected_residual_training import Reference
from fit_material import set_device
from fit_state import restored
from flow import configure
from history_basis import XOnlyCenter, native_defaults
from kinematics_data import digest, physical
from measured_attention import ANCHOR, ARMS, OUT, StateReadout, available
from projected_phase import short_issues
from state_data import Native, OUT as STATE_OUT, UNIT


def restore(arm,root,step):
    rec=json.loads((root/"receipt.json").read_text())
    f=root/f"{arm}_{step}.pt"
    assert digest(f)==rec["training"][arm]["weights"][str(step)]
    model=StateReadout().cuda().eval()
    model.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    return model


class Issue:
    def __init__(self,arm,root=OUT/"42",step=720):
        self.arm=arm
        self.model=restore(arm,root,step)
        self.native=Native()
        self.history=XOnlyCenter()
        self.aux=Support()
        self.simple=restored("simple_fit",42)
        identity=json.loads((STATE_OUT/"cache.json").read_text())["normalization"]
        self.mean=torch.as_tensor(identity["mean"],device="cuda").reshape(1,2,1,1,1)
        self.std=torch.as_tensor(identity["std"],device="cuda").reshape(1,2,1,1,1)
        self.steps=[]

    @torch.inference_mode()
    def run(self,x):
        if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite [N,2,20,32,64] physical velocity")
        x=x.contiguous()
        native_defaults()
        history,_,choice,_=self.history(x)
        support=short_issues(x,self.aux)
        configure()
        self.steps=[]
        stop=self.native.net.net.register_forward_pre_hook(lambda _,args:self.steps.append(int(args[1][0])))
        try:
            with Trajectory(self.native) as trace:
                b,_=trace.issue(Reference(None),None,x,0)
                assert trace.calls==4*len(x)
        finally:
            stop.remove()
        assert self.steps==[99,66,33,0]
        p=b+UNIT*self.simple.encoder((x-self.mean)/self.std,(b-self.mean)/self.std)
        native_defaults()
        fields=dict(x=x,support=support,strong_state_history=physical(history),native=b,empirical=physical(choice["empirical"]))
        d,*_=self.model(*available(fields,self.arm),self.arm)
        return p+d,p


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=ARMS)
    parser.add_argument("observed",type=Path)
    parser.add_argument("forecast",type=Path)
    parser.add_argument("--step",type=int,default=720)
    a=parser.parse_args()
    set_device()
    x=torch.as_tensor(np.load(a.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
    one=x.ndim==4
    p,_=Issue(a.arm,step=a.step).run(x[None] if one else x)
    np.save(a.forecast,(p[0] if one else p).cpu().numpy())
