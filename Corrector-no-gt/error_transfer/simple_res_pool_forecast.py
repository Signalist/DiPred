"""Release complete autonomous velocity trajectories from a single observed 20-frame prefix."""
from pathlib import Path

import torch

from flow import CHECKPOINT,Native,sha
from research.corrector_simple_baseline.model import network
from .simple_res_velocity import VelocityCorrespondence


class Forecast:
    def __init__(self,seed=42,budget=960,weights=None):
        path=Path(weights) if weights is not None else Path(__file__).parent/"weights"/f"simple_res_pool_release_{budget}_{seed}.pt"
        bundle=torch.load(path,map_location="cpu")
        self.base=Native()
        if bundle["backbone_sha256"]!=sha(CHECKPOINT):
            raise ValueError("velocity head and diffusion checkpoint differ")
        self.scale=bundle["scale"]
        self.net=VelocityCorrespondence(network("cuda"),bundle["operator"],self.base.std,self.scale).cuda()
        self.net.load_state_dict(bundle["model"])
        self.net.eval().requires_grad_(False)

    @torch.inference_mode()
    def __call__(self,initial,horizon,observe=None):
        if (initial.ndim!=5 or tuple(initial.shape[1:])!=(2,20,32,64) or not len(initial)
                or not initial.is_cuda or initial.dtype!=torch.float32):
            raise ValueError("expected nonempty CUDA float32 [batch,2,20,32,64]")
        if not isinstance(horizon,int) or not 20<=horizon<=960 or horizon%20:
            raise ValueError("expected a multiple of 20 between 20 and 960")
        h=initial.contiguous()
        outputs=[]
        for t in range(0,horizon,20):
            p=self.base(h)
            residual=self.scale*self.net((h-self.base.mean)/self.base.std,(p-self.base.mean)/self.base.std)
            v=(p+residual).contiguous()
            if observe is not None:
                observe(t,h,p,residual,v)
            outputs.append(v)
            h=v
        return torch.cat(outputs,2)
