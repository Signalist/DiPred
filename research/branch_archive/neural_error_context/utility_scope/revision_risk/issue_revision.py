"""Issue the trained twenty-frame corrector from a single measured window."""

import argparse
from pathlib import Path

import numpy as np
import torch

from cadence_data import Context, Issue
from fit_revision import SCREEN, restore
from history_basis import XOnlyCenter, native_defaults
from kinematics_data import device
from revision_model import ANCHORS, ARMS
from score_pairs import issue


class RevisionIssue:
    def __init__(self, root, seed, arm, anchor):
        device()
        native_defaults()
        self.corrector,_ = restore(root,seed,arm)
        self.native = Issue("strong")
        self.context = Context()
        self.history = XOnlyCenter()
        self.anchor = anchor
        self.denoises = 0

    @torch.inference_mode()
    def __call__(self, observed):
        x = observed[None] if observed.ndim==4 else observed
        if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite physical velocities in [N,2,20,32,64]")
        x = x.contiguous()
        fields,self.denoises = issue(x,self.native,self.context,self.history)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            future,_,_ = self.corrector(x,fields["history"],fields["ordinary"],fields["native"],anchors=(self.anchor,))
        return future[self.anchor]


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("anchor",choices=ANCHORS)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("observed",type=Path)
    p.add_argument("future",type=Path)
    p.add_argument("--output",type=Path,default=SCREEN)
    p.add_argument("--seed",type=int,default=42)
    a = p.parse_args()
    x = torch.as_tensor(np.load(a.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
    y = RevisionIssue(a.output,a.seed,a.arm,a.anchor)(x)
    np.save(a.future,y.cpu().numpy())
