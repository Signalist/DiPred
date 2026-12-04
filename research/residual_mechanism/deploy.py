"""CUDA inference from exactly one measured velocity prefix."""
import json
import torch
from torch import nn
from research.structured_residual.core import Native
from research.simpleres_regression.model import delta
from research.residual_20to20.data import digest
from .common import base_model,OUT
from .evaluate import restore
from .long200.data import LONG
from .long200.roll import iter_issued,load_head


class Predictor(nn.Module):
    """Input and output [batch, u/v, physical time, 32, 64]. Input time must be 20."""
    def __init__(self,horizon=20,stride=20,seed=42,method=None):
        super().__init__()
        if horizon not in (20,200) or stride not in (1,20) or (horizon==20 and stride!=20):
            raise ValueError("Require direct 20 frames or autonomous 200 with stride 20 or 1")
        if seed not in (42,7,109): raise ValueError("Unknown released seed")
        if method is None:
            method="simple" if horizon==20 else json.loads((LONG/"deployment.json").read_text())["chosen"][str(stride)]
        self.horizon,self.stride,self.method=horizon,stride,method
        self.native=Native()
        self.spec=None if method in ("native","pdf","corr") else base_model(seed)
        self.head=None
        if self.spec: self.base=self.spec[0].eval()
        if method in ("native","simple"): return
        if horizon==200 and stride==20 and method in ("pdf","corr","parallel"):
            if method=="pdf":
                from research.simpleres_regression.history import old
                self.archived=old(seed)
                self.head=self.archived[0]
            elif method=="parallel":
                from .long200.parallel import load_parallel
                self.head=load_parallel(seed)
            elif seed==42:
                from research.simpleres_regression.corr import load_net
                self.head=load_net("nnfree",20,42)
            else: raise ValueError("The archival CORR head was released only for seed 42")
        elif horizon==20:
            lock=json.loads((OUT/"lock.json").read_text())
            key=f"{method}-{seed}.pt"
            if method not in lock["formal"] or digest(OUT/key)!=lock["weights"][key]:
                raise ValueError("Unknown or altered short-horizon head")
            self.head=restore(method,seed)[0]
        elif method.startswith("trajectory_") and stride==20:
            from .long200.trajectory import load_trajectory
            self.head=load_trajectory(method,seed)
        elif method.startswith("single_") and stride==1:
            from .long200.single import load_single
            self.head=load_single(method,seed)
        elif method in ("anchor","anchor_only","direct","recent"):
            lock=json.loads((LONG/"lock.json").read_text())
            key=f"{method}-own-{seed}-selected.pt"
            if digest(LONG/key)!=lock["weights"][key]: raise ValueError("Long head hash mismatch")
            self.head=load_head(method,seed)[0]
        else: raise ValueError("Unknown method for this horizon and stride")

    @torch.no_grad()
    def forward(self,history):
        if history.ndim!=5 or history.shape[1:]!=(2,20,32,64):
            raise ValueError("Expected [batch,2,20,32,64] observed velocity")
        h=history.to(device=self.native.mean.device,dtype=self.native.mean.dtype).contiguous()
        if self.horizon==200:
            if self.method=="pdf":
                return torch.cat([p for _,_,_,p in iter_issued(self.native,h,old=self.archived)],2)
            if self.method=="corr":
                from flow import blocks
                return torch.cat([p for _,_,_,p in blocks(self.native,h,200,20,self.head)],2)
            if self.method=="parallel":
                from .long200.parallel import parallel_forecast
                return parallel_forecast(self.head,h,self.native(h),self.spec).transpose(1,2).flatten(2,3)
            emitted=[p[:,:,:self.stride] for _,_,_,p in iter_issued(self.native,h,self.spec,self.head,self.stride)]
            return torch.cat(emitted,2)
        b=self.native(h)
        if self.spec is None: return b
        m,k,mu,sd=self.spec
        f=b+delta(m,k,h,b,mu,sd)
        if self.head is None: return f
        a,c=self.head(h,b,f,mu,sd)
        return f+a+c
