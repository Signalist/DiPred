"""Physical forecast API for short, unobserved, and score-before-reveal streams."""
import torch
from research.temporal_residual.deploy import checked
from .common import Native, SEEDS, OUT, read
from .score import net_for, issue


class Predictor:
    def __init__(self,task="short",method=None,seed=42):
        if task not in ("short","unobserved","lttta") or seed not in SEEDS: raise ValueError((task,seed))
        self.task=task
        self.native=Native()
        self.net=net_for(method or read(OUT/"freeze.json")["calibration_pick"],task,seed,self.native)
        self.pending=None
        self.h=None

    @torch.inference_mode()
    def __call__(self,history):
        if self.task=="lttta": raise RuntimeError("Use reset, issue and score_and_reveal for measured streams")
        h=checked(history)
        if hasattr(self.net,"reset"): self.net.reset(h)
        outputs=[]
        for _ in range(1 if self.task=="short" else 9):
            h,_=issue(self.net,self.task,h)
            outputs.append(h)
        return torch.cat(outputs,2)

    def reset(self,initial):
        if self.task!="lttta": raise RuntimeError("reset requires a measured stream")
        self.h=checked(initial).clone()
        if hasattr(self.net,"reset"): self.net.reset(self.h)
        self.count=0
        self.pending=None

    @torch.inference_mode()
    def issue(self):
        if self.task!="lttta" or self.h is None or self.pending is not None or self.count>=9:
            raise RuntimeError("Invalid issue sequence")
        self.pending,_=issue(self.net,self.task,self.h)
        self.count+=1
        return self.pending.clone()

    @torch.inference_mode()
    def score_and_reveal(self,truth):
        if self.pending is None: raise RuntimeError("Issue a block before scoring")
        y=checked(truth)
        if y.shape!=self.pending.shape: raise ValueError("Measurement shape differs from issued block")
        score=(self.pending.double()-y.double()).square().mean((-1,-2))
        if hasattr(self.net,"reveal"): self.net.reveal(y)
        self.h=y.clone()
        self.pending=None
        return score
