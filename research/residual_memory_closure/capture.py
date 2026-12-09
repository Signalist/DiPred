"""Profile exact replay of the frozen denoiser on a fixed training batch size."""
import time
import numpy as np
import torch
from research.temporal_residual.data import panel
from research.residual_autoresearch.window import DifferentiableNative
from .common import OUT,job,write


class DenoiserReplay:
    def __init__(self,native,batch):
        self.module=native.predictor.net
        self.original=self.module.forward
        self.graph=None
        self.batch=batch
        self.warm_denoisers=0

    def forward(self,x,labels,h):
        if torch.is_grad_enabled() or len(h)!=self.batch:return self.original(x,labels,h)
        if self.graph is None:
            self.args=[i.clone() for i in (x,labels,h)]
            side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):self.original(*self.args)
            torch.cuda.current_stream().wait_stream(side);self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.output=self.original(*self.args)
            self.warm_denoisers=4
        for dest,src in zip(self.args,(x,labels,h)):dest.copy_(src)
        self.graph.replay()
        return self.output.clone()

    def enable(self):self.module.forward=self.forward
    def disable(self):self.module.forward=self.original


@torch.inference_mode()
def main():
    h,_,_,_=panel("validation");h=h[:16];n=DifferentiableNative()
    with job("CAPTURE-4","unobserved-RESET-337-w32","numerical-profile",dict(batch=4,windows=4,different_histories=True),60) as stat:
        replay=DenoiserReplay(n,4)
        def sample():
            out=[];dt=[]
            for _ in range(3):
                for x in h.split(4):
                    torch.cuda.synchronize();tic=time.perf_counter()
                    out.append(n(x.contiguous()));torch.cuda.synchronize();dt.append(time.perf_counter()-tic)
            return out,float(np.median(dt))
        a,ta=sample();replay.enable();b,tb=sample();replay.disable();c,tc=sample()
        diff=max(float((x-y).abs().max()) for x,y in zip(a,b))
        exact=all(torch.equal(x,y) for x,y in zip(a,b))
        assert all(torch.equal(x,y) for x,y in zip(a,c))
        write(OUT/"capture-profile.json",dict(batch=4,exact=exact,max_error=diff,original_seconds=[ta,tc],capture_seconds=tb,extra_denoisers=replay.warm_denoisers))
        stat.update(calls=n.calls+replay.warm_denoisers//4,result="capture-profile.json")
if __name__=="__main__":main()
