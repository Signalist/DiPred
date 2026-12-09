"""Complete 20-frame publishing interface; evaluation uses the identical native sampler."""
import torch
from .core import Endpoints
from .diagnostics import load

class Forecast:
    def __init__(self,initial,proto,anchor,net=None,ep=None,tape=None):
        if proto not in ('A','B') or (proto=='B')!=(anchor=='stack'):
            raise ValueError('Unsupported deployment pair')
        if tape is not None and proto!='B':
            raise ValueError('Protocol A requires a live forecast at its own history')
        if initial.ndim!=5 or initial.shape[1:]!=(2,20,32,64) or not initial.isfinite().all():
            raise ValueError('Expected a finite 20-frame velocity history')
        self.ep=ep if ep is not None else Endpoints()
        self.net,self.proto,self.anchor=net,proto,anchor
        self.x=self.h=initial.detach().contiguous().clone()
        self.r=torch.zeros_like(self.h)
        self.tape=tape
        self.stack=self.ep.base.stack(len(initial),'stack') if proto=='B' and tape is None else None
        self.j=0
        self.pending=False

    @classmethod
    def from_run(cls,initial,name,ep=None):
        model,spec=load(name)
        return cls(initial,spec['protocol'],spec['anchor'],model,ep)

    @torch.no_grad()
    def issue(self):
        if self.pending or self.j>=9:raise RuntimeError('Outstanding reveal or end of forecast')
        if self.tape is None:
            self.b=self.ep.n(self.h.contiguous())
            if self.proto=='B':
                self.s=self.stack.issue(self.h)
            elif self.anchor=='corr':
                self.s=self.b+self.ep.corr(self.x,self.h,self.b,20*self.j)
            else:
                self.s=self.ep.base.issue('affine_mask',self.x,self.h,self.j)
        else:
            self.b,self.s=self.tape[:,self.j].unbind(1)
        p=self.net.field(self.h,self.r,self.b,self.s,self.j) if self.net else self.s
        self.j+=1
        if self.proto=='A':
            self.h=p.detach().clone();self.r=self.h-self.b
        else:
            self.pending=True
        return p

    @torch.no_grad()
    def reveal(self,y):
        if self.proto!='B' or not self.pending:raise RuntimeError('Only an outstanding complete B publication accepts a reveal')
        if y.shape!=self.h.shape or not y.isfinite().all():raise ValueError('Invalid measured window')
        self.h=y.to(self.h).detach().clone()
        self.r=self.h-self.b
        if self.stack is not None:self.stack.reveal(self.h)
        self.pending=False
