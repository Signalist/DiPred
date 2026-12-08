"""Deployment API. Only complete published B blocks accept a measurement."""
import torch
from .data import Bases, REFERENCES
from .fit import load_weights
from .model import ARMS, correct


class Forecast:
    def __init__(self, observed, protocol, arm='physical', base=None, parameters=None):
        if protocol not in REFERENCES or arm not in (*ARMS,'reference'):
            raise ValueError('Unknown protocol or arm')
        if observed.ndim!=5 or observed.shape[1:]!=(2,20,32,64) or not torch.isfinite(observed).all():
            raise ValueError('Expected finite [batch,2,20,32,64] physical velocities')
        self.base = Bases() if base is None else base
        self.ops,self.heads = load_weights(protocol) if parameters is None else parameters
        self.protocol,self.arm=protocol,arm
        self.h=self.initial=observed.detach().cuda().clone()
        self.stack=self.base.stack(len(observed),'stack') if protocol=='B' else None
        self.r=torch.zeros_like(self.h)
        self.pending=False
        self.block=0

    @torch.no_grad()
    def issue(self):
        if self.pending or self.block>=9:
            raise RuntimeError('Outstanding reveal or end of trajectory')
        self.native=self.base.e.native(self.h.contiguous())
        self.reference=(self.stack.issue(self.h) if self.stack is not None else
                        self.base.issue(REFERENCES['A'],self.initial,self.h,self.block))
        p=self.reference
        if self.arm!='reference':
            p=correct(self.arm,self.h,self.r,self.native,p,self.ops,self.heads['strong',self.arm])
        self.block+=1
        if self.protocol=='A':
            self.h=p.detach().clone()
            self.r=self.h-self.native
        else:
            self.pending=True
        return p

    @torch.no_grad()
    def reveal(self, measurement):
        if not self.pending or self.protocol!='B':
            raise RuntimeError('Only reveal a complete outstanding B publication')
        if measurement.shape!=self.h.shape or not torch.isfinite(measurement).all():
            raise ValueError('Invalid measurement')
        self.h=measurement.detach().to(self.h).clone()
        self.stack.reveal(self.h)
        self.r=self.h-self.native
        self.pending=False

