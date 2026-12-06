"""Run the trained residual lookup on a single legal 20-frame history."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cadence_data import Context, Issue
from episode_data import Support
from history_basis import XOnlyCenter, native_defaults
from kinematics_data import device, digest, physical
from learned_lookup import ARMS, HERE, OUT, LookupCorrector, forecast_inputs, physical_output
from projected_phase import gather_order, short_issues
from score_pairs import issue


class LookupIssue:
    def __init__(self,arm,root=OUT,seed=42):
        device()
        native_defaults()
        self.arm = arm
        self.history = XOnlyCenter()
        self.support = Support()
        self.native = Issue("strong") if arm != "history_only" else None
        self.context = Context() if self.native is not None else None
        self.denoises = 0
        details = json.loads((root/str(seed)/"receipt.json").read_text())
        weight = root/str(seed)/f"{arm}.pt"
        assert details["code"]==digest(HERE/"learned_lookup.py")
        assert digest(weight)==details["models"][arm]["weights"]
        self.net = LookupCorrector().cuda().eval()
        self.net.load_state_dict(torch.load(weight,map_location="cpu"))

    @torch.inference_mode()
    def __call__(self,observed):
        x = observed[None] if observed.ndim==4 else observed
        if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite physical observed velocity [N,2,20,32,64]")
        if self.native is None:
            h,*_ = self.history(x)
            h = physical(h)
            b = c = h
            self.denoises = 0
        else:
            forecast,self.denoises = issue(x.contiguous(),self.native,self.context,self.history)
            h,c,b = (forecast[k] for k in ("history","ordinary","native"))
        support = short_issues(x,self.support)
        fields,basis = forecast_inputs(x,h,c,b,support,history_only=self.arm=="history_only")
        if self.arm == "mistimed":
            error = fields["errors"]
            id_ = gather_order(x)[:,None,:,None].expand_as(error)
            fields["errors"] = error.gather(-2,id_)
        d,_,_ = physical_output(self.net,fields,basis,fixed=self.arm=="fixed_key")
        return h+d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("observed",type=Path)
    p.add_argument("forecast",type=Path)
    p.add_argument("--output",type=Path,default=OUT)
    p.add_argument("--seed",type=int,default=42)
    a = p.parse_args()
    obs = torch.as_tensor(np.load(a.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
    result = LookupIssue(a.arm,a.output,a.seed)(obs)
    np.save(a.forecast,result.cpu().numpy())
