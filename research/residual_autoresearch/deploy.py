"""A legal release stream. Future observations enter only through score_and_reveal."""
import torch
from research.temporal_residual.deploy import checked
from research.temporal_residual.evaluation import Forecast
from research.observable_dynamics.score import measures
from .window import Foundation,Window,DifferentiableNative
from .state import State,inputs
from .poles import Poles,coordinates
from .memory import Memory,modes
from .staggered import Staggered,shifted,spectra
from .record import MODELS,SEEDS


class Predictor:
    def __init__(self,kind,seed,steps,task):
        if task not in ("short","unobserved","lttta"):raise ValueError(task)
        ck=torch.load(MODELS/f"{kind}-{seed}-{steps}.pt",map_location="cuda")
        assert ck["kind"]==kind and ck["seed"]==seed and ck["simple_seed"]==SEEDS[seed]
        self.native=DifferentiableNative();self.task=task;self.kind=kind
        self.state=kind.startswith("S-")
        if kind.startswith("J-") and task!="unobserved": raise ValueError((kind,task))
        if kind.startswith("W-") and task=="unobserved": raise ValueError((kind,task))
        self.staggered=kind.startswith("V-")
        if self.staggered and task!="lttta": raise ValueError((kind,task))
        self.pole=kind.startswith("F-")
        if self.pole and task=="unobserved":raise ValueError((kind,task))
        self.memory=kind.startswith("M-")
        if self.memory and task!="unobserved":raise ValueError((kind,task))
        head=Staggered(kind) if self.staggered else (State(kind) if self.state else Window(kind))
        if isinstance(head,Window):
            head.legacy_sum_order=(steps==180 and kind!="J-Z") or steps==500
        if self.pole:head=Poles(kind)
        if self.memory:head=Memory(kind)
        self.head=head.cuda().eval().requires_grad_(False)
        if self.staggered:self.alternative=Forecast("simple",SEEDS[seed],self.native)
        self.head.load_state_dict(ck["model"])
        self.base=Forecast("simple",SEEDS[seed],self.native) if self.state else Foundation(task,SEEDS[seed],self.native)
        self.pending=None;self.h=None

    def reset(self,history):
        self.h=checked(history).clone();self.initial=self.h;self.j=0;self.previous=None
        self.prior=torch.zeros_like(self.h[:,:,:1]);self.pending=None

    @torch.inference_mode()
    def issue(self,b=None):
        if self.h is None or self.j>=(1 if self.task=="short" else 9) or self.pending is not None: raise RuntimeError("Invalid issue sequence")
        if self.state:
            s,b=self.base.issue(self.h,b)
            p=s+.02*self.head(inputs(self.h,b,s));tile=s
        else:
            s,b,tile=self.base.issue(self.initial,self.h,self.j,self.prior,b)
            if self.staggered:
                p=s if self.previous is None else s+self.head(spectra(self.h,b,s,shifted(self.alternative,self.previous,self.h)))
            elif self.memory:
                ages=torch.full((len(s),),self.j,device=s.device)
                p=s+self.head(modes(self.initial),modes(self.h),modes(s),ages)
            elif self.pole:p=s+self.head(*coordinates(self.h,b,s,self.prior))
            else:p=self.head(self.initial,self.h,b,s,self.prior,self.j)
        if not torch.isfinite(p).all(): raise FloatingPointError((self.kind,self.j))
        self.j+=1
        if self.task=="lttta":self.pending=p;self.reference=tile
        else:self.h=p
        return p.clone()

    @torch.inference_mode()
    def score_and_reveal(self,truth):
        if self.task!="lttta" or self.pending is None: raise RuntimeError("Issue before measuring")
        truth=checked(truth)
        if truth.shape!=self.pending.shape: raise ValueError("measured shape")
        metrics=measures(self.pending,truth)
        self.prior=(truth-self.reference).mean(2,keepdim=True)
        self.previous=self.h
        self.h=truth.clone();self.pending=None
        return metrics

    @torch.inference_mode()
    def predict(self,h):
        if self.task=="lttta": raise RuntimeError("Use measured stream")
        self.reset(h)
        return torch.cat([self.issue() for _ in range(1 if self.task=="short" else 9)],2)
