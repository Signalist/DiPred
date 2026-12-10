"""Observed-only standalone issue for the learned modal corrector."""

import argparse
from pathlib import Path

import numpy as np
import torch

from cadence_data import Context, Issue
from dense_hindcast import support_error
from episode_data import Support
from fit_modal import OUT, restore
from history_basis import XOnlyCenter, native_defaults
from kinematics_data import device
from modal_model import ANCHORS, ARMS, spaces
from score_pairs import issue


class ModalIssue:
    def __init__(self,anchor,arm,out=OUT):
        device()
        native_defaults()
        self.model,_ = restore(out,arm)
        self.native,self.context,self.history,self.support = Issue("strong"),Context(),XOnlyCenter(),Support()
        self.anchor = anchor
        self.denoises = 0

    @torch.inference_mode()
    def __call__(self,observed):
        x = observed[None] if observed.ndim==4 else observed
        if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite physical observed velocity [N,2,20,32,64]")
        q,self.denoises = issue(x.contiguous(),self.native,self.context,self.history)
        h,c,b = (q[name] for name in ("history","ordinary","native"))
        e = support_error(x,self.support)
        actual = spaces(x,h,b)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            result,_,_ = self.model(x,h,c,b,e,actual,use=(self.anchor,))
        return result[self.anchor]


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("anchor",choices=ANCHORS)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("observed",type=Path)
    p.add_argument("forecast",type=Path)
    p.add_argument("--output",type=Path,default=OUT)
    a = p.parse_args()
    x = torch.as_tensor(np.load(a.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
    y = ModalIssue(a.anchor,a.arm,a.output)(x)
    np.save(a.forecast,y.cpu().numpy())
