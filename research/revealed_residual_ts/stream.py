"""Causal 20-frame issue/reveal API. A new Stream resets weights, optimizer, memory and generator."""
import time
from collections import deque
from dataclasses import dataclass
import torch
from research.structured_residual.core import Native
from .data import OUT,json
from .model import draw_ensemble,generator,noise_seed,selected

@dataclass
class Issue:
    raw:torch.Tensor
    correction:torch.Tensor
    issued:torch.Tensor
    window:int

class Stream:
    def __init__(self,initial,file,kind='direct',seed=42,steps=None,draws=None,gain=None,
                 online=(0.,0,1),native=None,model=None,track_update=False):
        self.h=initial.detach().cuda().clone()
        if self.h.shape!=(1,2,20,32,64):raise ValueError('One physical trajectory, [1,2,20,32,64]')
        self.file,self.kind,self.seed=file,kind,seed
        defaults={'steps':2,'draws':1,'gain':0.}
        if kind=='ts' and any(x is None for x in (steps,draws,gain)):
            defaults=json.loads((OUT/'fixed-lock.json').read_text())
        self.steps=defaults['steps'] if steps is None else steps
        self.draws=defaults['draws'] if draws is None else draws
        self.gain=defaults['gain'] if gain is None else gain
        self.native=Native() if native is None else native
        self.model=None if kind=='raw' else (selected(kind,seed) if model is None else model)
        self.lr,self.updates,length=online
        self.replay=deque(maxlen=length)
        self.optimizer=None
        if self.lr:
            if model is not None:raise ValueError('Online streams own independent checkpoints')
            self.model.requires_grad_(False)
            params=self.model.net.future.requires_grad_(True).parameters()
            self.optimizer=torch.optim.Adam(params,lr=self.lr)
        self.previous=None;self.pending=None;self.number=0
        self.update_log=[];self.draw_outputs=None
        self.track_update=track_update;self.pre_update=None

    @torch.no_grad()
    def predict(self):
        if self.pending is not None:raise RuntimeError('Reveal the pending window first')
        b=self.native(self.h.contiguous()).detach()
        self.draw_outputs=None
        if self.previous is None or self.kind=='raw':d=torch.zeros_like(b)
        elif self.kind=='ts':
            self.draw_outputs=draw_ensemble(self.model,self.h,self.previous,b,[self.file],self.number,
                                            self.seed,self.draws,self.steps,self.gain)
            d=self.draw_outputs.mean(0)
        else:d=self.model.direct(self.h,self.previous,b)
        self.number+=1
        self.pending=Issue(b.clone(),d.clone(),(b+d).clone(),self.number)
        return Issue(b.clone(),d.clone(),(b+d).clone(),self.number)

    def reveal(self,truth):
        if self.pending is None:raise RuntimeError('Issue a window before reveal')
        y=truth.detach().to(self.h)
        if y.shape!=self.h.shape or not torch.isfinite(y).all():raise ValueError('Need one finite complete window')
        p=self.pending
        residual=y-p.raw;error=y-p.issued
        if self.optimizer is not None and self.previous is not None:
            if self.track_update:
                self.pre_update={k:v.detach().clone() for k,v in self.model.net.future.state_dict().items()}
            self.replay.append((self.h,self.previous,p.raw,y.clone()))
            samples=[torch.cat(v) for v in zip(*self.replay)]
            gseed=noise_seed(self.file,self.number,1000,self.seed)
            torch.cuda.synchronize();start=time.perf_counter()
            for step in range(self.updates):
                g=generator(gseed+step);self.optimizer.zero_grad(set_to_none=True)
                with torch.enable_grad():
                    loss=self.model.loss(*samples,g)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.net.future.parameters(),1.)
                    self.optimizer.step()
            with torch.no_grad():after=self.model.loss(*samples,generator(gseed+step))
            torch.cuda.synchronize()
            self.update_log.append(dict(window=self.number,pairs=len(self.replay),steps=self.updates,
                                        before=float(loss.detach()),after=float(after),seconds=time.perf_counter()-start))
        self.previous=p.raw.detach().clone();self.h=y.clone();self.pending=None
        return residual,error
