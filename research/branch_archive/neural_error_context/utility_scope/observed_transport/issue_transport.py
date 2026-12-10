"""Standalone one-trajectory inference for a transport-assisted physical model."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cadence_data import Context, Issue
from dense_hindcast import support_error
from episode_data import Support
from history_basis import XOnlyCenter, native_defaults
from kinematics_data import device, digest
from score_pairs import issue
from transport_corrector import ARMS, TransportCorrector
from utility_model import ANCHORS


OUT = Path(__file__).resolve().parent/"screen"


class TransportIssue:
    def __init__(self,anchor,arm,root=OUT):
        device()
        native_defaults()
        path = root/"42"/f"{arm}.pt"
        receipt = json.loads(path.with_suffix(".json").read_text())
        assert digest(path)==receipt["weights"]
        self.net = TransportCorrector(receipt["scale"],arm).cuda().eval()
        self.net.load_state_dict(torch.load(path,map_location="cpu"))
        self.native,self.context,self.history,self.support = Issue("strong"),Context(),XOnlyCenter(),Support()
        self.anchor = anchor
        self.denoises = 0

    @torch.inference_mode()
    def __call__(self, observed):
        x = observed[None] if observed.ndim==4 else observed
        if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite observed velocity [N,2,20,32,64]")
        values,self.denoises = issue(x.contiguous(),self.native,self.context,self.history)
        e = support_error(x,self.support)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            r,_,_ = self.net(x,values["history"],values["ordinary"],values["native"],e,anchors=(self.anchor,))
        return r[self.anchor]


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("anchor",choices=ANCHORS)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("observed",type=Path)
    p.add_argument("prediction",type=Path)
    p.add_argument("--output",type=Path,default=OUT)
    a = p.parse_args()
    x = torch.as_tensor(np.load(a.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
    pred = TransportIssue(a.anchor,a.arm,a.output)(x)
    np.save(a.prediction,pred.cpu().numpy())
