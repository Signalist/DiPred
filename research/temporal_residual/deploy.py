"""Physical forecast API. Input and output axes are batch, u/v, time, y, x."""
import torch
from .data import OUT,Native,read
from .episode import Episode
from .evaluation import Forecast


def checked(h):
    if h.ndim!=5 or h.shape[1:]!=(2,20,32,64) or not torch.isfinite(h).all():
        raise ValueError("Expected finite physical velocity [N,2,20,32,64]")
    return h.to(device="cuda",dtype=torch.float32).contiguous()


class Predictor:
    def __init__(self,task="short",seed=42,method=None):
        if task not in ("short","unobserved","lttta"): raise ValueError(task)
        if seed not in (42,7,109): raise ValueError(seed)
        name=method or read(OUT/"lock.json")["winner"][task]
        self.task=task
        self.stateful=name.startswith("episode_")
        native=Native()
        self.net=Episode(name,task,seed,native) if self.stateful else Forecast(name,seed,native)
        self.pending=None

    @torch.inference_mode()
    def __call__(self,history):
        h=checked(history)
        if self.task=="lttta": raise RuntimeError("Use reset, issue and score_and_reveal for a measured stream")
        if self.stateful: self.net.reset(h)
        outputs=[]
        for _ in range(1 if self.task=="short" else 9):
            h,_=self.net.issue(h)
            outputs.append(h)
        return torch.cat(outputs,2)

    def reset(self,history):
        if self.task!="lttta": raise RuntimeError("This interface requires LTTTA")
        self.h=checked(history)
        self.pending=None
        self.count=0
        if self.stateful: self.net.reset(self.h)

    @torch.inference_mode()
    def issue(self):
        if self.task!="lttta" or not hasattr(self,"h") or self.count>=9 or self.pending is not None:
            raise RuntimeError("No measured history available for this issue")
        self.pending,_=self.net.issue(self.h)
        self.count+=1
        return self.pending.clone()

    @torch.inference_mode()
    def score_and_reveal(self,measured):
        if self.task!="lttta" or self.pending is None:
            raise RuntimeError("Issue a forecast first")
        y=checked(measured)
        if y.shape!=self.pending.shape: raise ValueError("Measurement shape differs from issued forecast")
        mse=(self.pending.double()-y.double()).square().mean((-1,-2))
        if self.stateful: self.net.reveal(y)
        self.h=y.clone()
        self.pending=None
        return mse
