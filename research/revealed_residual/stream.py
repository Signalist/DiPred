"""One trajectory per session. Only reveal() writes labels into state."""
import hashlib
import torch
from .data import DEVICE,CFG,OUT,digest,read_json
from .model import Corrector,condition


def state_hash(net):
    h=hashlib.sha256()
    if net is not None:
        for p in net.state_dict().values():
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class Stream:
    def __init__(self,arm,seed,steps=0,lr=0.,freeze_i=False):
        self.arm,self.seed,self.steps,self.lr=arm,seed,steps,lr
        self.net=None if arm=="Native" else Corrector(arm).to(DEVICE)
        if self.net is not None:
            path=OUT/str(seed)/(arm+".pt")
            assert digest(path)==read_json(path.with_suffix(".json"))["sha256"]
            self.initial=torch.load(path,map_location=DEVICE)
            if freeze_i:
                self.net.head.interpolator.requires_grad_(False)
        self.reset()

    def reset(self):
        if self.net is not None:
            self.net.load_state_dict(self.initial)
            self.net.eval()
        self.opt=torch.optim.AdamW([p for p in self.net.parameters() if p.requires_grad],lr=self.lr,weight_decay=.0001) if self.steps else None
        self.mem=self.pending=self.replay=None
        self.k=self.updates=0

    @torch.no_grad()
    def predict(self,h,b):
        # b is the already-issued deterministic forecast for h, supplied by
        # the frozen backbone or its checked shared cache. No label argument.
        if self.pending is not None:
            raise RuntimeError("reveal the outstanding block first")
        if h.shape!=(1,2,20,32,64) or h.shape!=b.shape:
            raise ValueError("expected one complete physical history and forecast")
        if self.mem is None:
            zero=torch.zeros_like(b)
            args=condition(h,b,zero,zero,zero,h.new_zeros(1))
        else:
            old_h,old_b,old_r,origin=self.mem
            assert origin==self.k-1
            args=condition(h,b,old_h,old_b,old_r,h.new_ones(1))
        self.pending=tuple(v.detach().clone() for v in args)
        d=self.net(*self.pending) if self.net is not None else torch.zeros_like(b)
        return d.detach(),(b+d).detach()

    def reveal(self,y):
        if self.pending is None:
            raise RuntimeError("issue a forecast first")
        args=self.pending
        if y.shape!=args[1].shape:
            raise ValueError("complete label block required")
        r=(y-args[1]).detach()
        # Save original pre-issue M, then train against realized backbone residual.
        self.replay=(args,r)
        for _ in range(self.steps):
            delta=self.net(*args)
            self.opt.zero_grad(set_to_none=True)
            ((delta-r)/CFG["unit"]).square().mean().backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(),2)
            self.opt.step()
            self.updates+=1
        self.mem=(args[0],args[1],r,self.k)
        self.k+=1
        self.pending=None
