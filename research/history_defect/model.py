"""Causal linear response to departures from the observed local dynamics."""
import torch
from torch import nn
from .observer import defects
from research.residual_mechanism.train import model as build_direct


class Response(nn.Module):
    def __init__(self,mode="matched",direct=True):
        super().__init__()
        self.direct=build_direct("SimpleRes") if direct else None
        self.mode=mode
        self.kernel=nn.Parameter(torch.zeros(2,2,20))
        times=torch.arange(20)
        self.register_buffer("lags",times[:,None]-times[None,:])

    def response(self,d):
        # Matrix multiplication implements 20 causal taps with zero pre-issue forcing.
        k=self.kernel[:,:,self.lags.clamp_min(0)]*(self.lags>=0)
        matrix=k.permute(0,2,1,3).reshape(40,40)
        return (matrix@d.flatten(1,2).flatten(2)).reshape_as(d)

    def components(self,h,b,d):
        direct=self.direct(h,b) if self.direct is not None else torch.zeros_like(b)
        return direct,self.response(d)

    def forward(self,h,b):
        d=defects(h.double(),b.double(),self.mode).to(b)
        direct,reply=self.components(h,b,d)
        return direct+reply
