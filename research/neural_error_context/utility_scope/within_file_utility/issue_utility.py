"""Issue the model from exactly one observed velocity history."""

import argparse
from pathlib import Path

import numpy as np
import torch

from cadence_data import Context, Issue
from dense_hindcast import support_error
from episode_data import Support
from fit_utility import SCREEN, restore
from history_basis import XOnlyCenter, native_defaults
from kinematics_data import device
from score_pairs import issue
from utility_model import ANCHORS, ARMS


class UtilityIssue:
    def __init__(self, root, seed, arm, anchor):
        device()
        native_defaults()
        self.model,_ = restore(root,seed,arm)
        self.native = Issue("strong")
        self.history = XOnlyCenter()
        self.context = Context()
        self.support = Support()
        self.anchor = anchor
        self.denoises = 0

    @torch.inference_mode()
    def __call__(self, observed):
        x = observed.unsqueeze(0) if observed.ndim==4 else observed
        if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite physical velocities with axes [N,2,20,32,64]")
        fields,self.denoises = issue(x.contiguous(),self.native,self.context,self.history)
        e = support_error(x,self.support)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            points,_,_ = self.model(x,fields["history"],fields["ordinary"],fields["native"],e,anchors=(self.anchor,))
        return points[self.anchor]


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("anchor",choices=ANCHORS)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("observed",type=Path)
    p.add_argument("predictions",type=Path)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--output",type=Path,default=SCREEN)
    a = p.parse_args()
    x = torch.as_tensor(np.load(a.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
    y = UtilityIssue(a.output,a.seed,a.arm,a.anchor)(x)
    np.save(a.predictions,y.cpu().numpy())
