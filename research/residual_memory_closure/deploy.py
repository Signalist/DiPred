"""Issue-only legal predictor with a separately retained physical and latent history."""
import torch
from research.temporal_residual.deploy import checked
from research.residual_autoresearch.window import Foundation,DifferentiableNative
from research.observable_dynamics.score import measures
from .common import MODELS,SEEDS,SRC,sha
from .model import Closure
from .regional import Regional

class Predictor:
    def __init__(self,task,name,seed,mode="normal"):
        if task not in ("short","unobserved","lttta"):raise ValueError(task)
        self.task=task;self.mode=mode;self.name=name;self.native=DifferentiableNative()
        self.base=Foundation(task,SEEDS[seed],self.native);self.head=None;self.direct=False
        if name!="REF":
            ck=torch.load(MODELS/(name+".pt"),map_location="cpu");cfg=ck["config"]
            assert ck["seed"]==seed and ck["simple_seed"]==SEEDS[seed] and ck["source_sha"]==sha(SRC)
            if cfg["task"]!=task and not (cfg["task"]=="direct" and task in ("short","lttta")):raise ValueError(cfg["task"])
            self.direct=cfg["task"]=="direct"
            head=Regional(cfg["kind"]) if cfg["kind"] in ("RPOOL","RFULL","RTIED","RLOW","RSHRINK") else Closure(cfg["kind"],cfg["width"])
            self.head=head.cuda().eval().requires_grad_(False)
            self.head.load_state_dict(ck["weights"])
        self.pending=None;self.h=None

    def reset(self,h):
        self.h=checked(h).clone();self.initial=self.h;self.j=0
        self.prior=torch.zeros_like(self.h[:,:,:1])
        self.z=self.anchor=self.scale=self.pending=None;self.diag={}

    @torch.no_grad()
    def issue(self,b=None):
        if self.h is None or self.j>=(1 if self.task=="short" else 9) or self.pending is not None:raise RuntimeError("Invalid issue sequence")
        p,b,tile=self.base.issue(self.initial,self.h,self.j,self.prior,b)
        if getattr(self,"trace",False):self.conditional=p
        if self.head is not None:
            if self.direct:self.z=self.anchor=self.scale=None
            p,self.z,self.anchor,self.scale,self.diag=self.head.correct(self.h,b,p,self.z,self.anchor,self.scale,self.mode)
        if not torch.isfinite(p).all():raise FloatingPointError((self.name,self.j))
        self.j+=1
        if self.task=="lttta":self.pending=p;self.tile=tile
        else:self.h=p
        return p.clone()

    @torch.no_grad()
    def score_and_reveal(self,y):
        if self.pending is None or self.task!="lttta":raise RuntimeError("A saved issue is required")
        y=checked(y)
        if self.pending.shape!=y.shape:raise ValueError(y.shape)
        metrics=measures(self.pending,y)
        if self.head is not None:self.z=self.head.reveal(self.z,self.pending,y,self.scale,self.mode)
        self.prior=(y-self.tile).mean(2,keepdim=True);self.h=y.clone();self.pending=None
        return metrics

