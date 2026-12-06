"""Issue a legal diagnostic transition forecast using one frozen DiPred trajectory."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cadence_data import Context, Issue
from episode_data import Support
from history_basis import XOnlyCenter, native_defaults
from innovation_probe import integrated
from kinematics_data import device, digest
from score_pairs import issue
from signed_transition import ARMS, freeze_inputs, untile
from transition_probe import HERE, features


class TransitionIssue:
    def __init__(self,mode,arm,readout):
        device()
        native_defaults()
        if mode not in ("ordinary","strong_history") or arm not in ARMS:
            raise ValueError("choose a future centre and a free readout")
        self.mode,self.arm,self.readout=mode,arm,readout
        self.helper=Support()
        self.native,self.context,self.history=Issue("strong"),Context(),XOnlyCenter()
        self.denoises=0
        if readout == "integrated":
            model=HERE/"innovation/receipt.json"
            code=HERE/"innovation_probe.py"
            key="/".join((readout,mode,arm))
        elif readout == "level":
            model=HERE/"screen/receipt.json"
            code=HERE/"transition_probe.py"
            key="/".join((mode,"free",arm))
        else:
            raise ValueError("choose either level or integrated")
        meta=json.loads(model.read_text())
        assert meta["code"]==digest(code)
        self.weight=torch.tensor(meta["coefficients"][key],device="cuda",dtype=torch.float32)

    @torch.inference_mode()
    def cached(self,x,h,c,b):
        know,driver,a,centre=freeze_inputs(self.mode,x,h,c,b,self.helper)
        if self.readout=="integrated":
            v=integrated(know,driver,a.get(self.arm))
        else:
            v=features(self.mode,"free",know,driver,a.get(self.arm),None)
        d=untile(v @ self.weight)
        d=d-d.mean(2,keepdim=True)
        return centre+d

    @torch.inference_mode()
    def __call__(self,observed):
        x=observed[None] if observed.ndim==4 else observed
        if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected physical velocity [N,2,20,32,64]")
        fields,self.denoises=issue(x.contiguous(),self.native,self.context,self.history)
        return self.cached(x,fields["history"],fields["ordinary"],fields["native"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("centre",choices=("ordinary","strong_history"))
    p.add_argument("arm",choices=ARMS)
    p.add_argument("readout",choices=("level","integrated"))
    p.add_argument("observed",type=Path)
    p.add_argument("forecast",type=Path)
    a=p.parse_args()
    x=torch.as_tensor(np.load(a.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
    y=TransitionIssue(a.centre,a.arm,a.readout)(x)
    np.save(a.forecast,y.cpu().numpy())
