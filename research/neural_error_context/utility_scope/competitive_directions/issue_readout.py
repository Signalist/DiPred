"""Issue the learned two-direction increment from only an observed velocity window."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cadence_data import AMP, Context, Issue, UNIT, acquire, unpack
from causal_state import state_inputs
from direction_data import features_from, physical, tiles
from episode_data import Support, observed_stats
from fit_readout import LocalReadout
from kinematics_data import device, digest, observed
from readout_data import frozen_state, proposal_space
from strong_center import ANCHOR, frozen_center


class CompetitiveIssue:
    def __init__(self, path):
        device()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        path = Path(path)
        record = json.loads(path.with_suffix(".json").read_text())
        if digest(path) != record["weights"] or any(
                d["anchor"] != digest(ANCHOR) for d in record["datasets"].values()):
            raise ValueError("Checkpoint identity mismatch")
        weight = torch.load(path,map_location="cpu")
        self.center = weight["center"]
        self.arm = weight["arm"]
        self.model = LocalReadout(weight["width"]).cuda().eval().requires_grad_(False)
        self.model.load_state_dict(weight["weights"])
        self.context = Context()
        self.native = Issue("strong")
        self.history = frozen_center()
        self.retained = frozen_state() if self.center == "strong_state" else None
        self.support = Support()
        self.denoises = 0

    @torch.inference_mode()
    def __call__(self,x):
        if x.ndim == 4:
            x = x[None]
        if x.ndim != 5 or x.shape[1:] != (2,20,32,64) or not torch.isfinite(x).all():
            raise ValueError("Expected finite [N,2,20,32,64] physical velocity")
        x = x.contiguous()
        b,f,_,self.denoises = acquire(self.native.native,x)
        assert self.denoises == 4*len(x)
        direct = b + UNIT*unpack(self.native.direct((f-self.native.norm["mean"])/self.native.norm["scale"])[0])
        p,refs = self.context(x,b,direct,benchmarks=True)
        keys = ("hist","support","history_issue","center","scale")
        with torch.autocast(device_type="cuda",dtype=AMP):
            hist = tiles(self.history(*[p[k].float() for k in keys],None))
        query = features_from(x,p["support"].float(),refs)
        if self.retained is not None:
            for k in ("mag","odd","u"):
                query[k] = query[k].half()
            center = hist+self.retained(*state_inputs(query,slice(None),"state_carry"))
        else:
            center = tiles(refs["ordinary_logit"])
        axes = {k:tiles(t) for k,t in refs.items()}
        measured,persistence,_,_ = observed(x)
        cross = observed_stats(x,self.support)["cross"].reshape(len(x),6,4,4,8,4).mean(2).movedim(1,3)
        cross = cross.reshape(len(x),4,8,24)
        native,alternatives,feat = proposal_space(tiles(x),center,hist,axes,cross,
                                                  torch.cat((measured,persistence),-1))
        a = self.model(feat,query["unit"][:,0])[:,None,:,:,None,:]
        delta = (a*torch.stack((native,alternatives[self.arm]),-1)).sum(-1)
        return physical(center+delta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed")
    p.add_argument("forecast")
    p.add_argument("checkpoint")
    a = p.parse_args()
    x = torch.as_tensor(np.load(a.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
    np.save(a.forecast,CompetitiveIssue(a.checkpoint)(x).cpu().numpy())
