"""Reveal-only Adam adaptation on the exact issue conditions, reset at file boundaries."""
import time
import numpy as np
import torch
from torch.nn import functional as F
from .common import *
from .train import Panel


class Online:
    def __init__(self,seed,mode,rate,head_lr):
        self.net=chosen('map',seed)
        self.mode=mode;self.net.requires_grad_(mode!='state')
        self.state=torch.nn.Parameter(torch.zeros(1,2,4,8,device=w.DEVICE),requires_grad=mode!='head')
        groups=[]
        if mode!='state':groups.append(dict(params=list(self.net.parameters()),lr=head_lr))
        if mode!='head':groups.append(dict(params=[self.state],lr=rate))
        self.opt=torch.optim.Adam(groups)
        self.steps=self.labels=0;self.pending=None

    def _increment(self,args):
        bias=F.interpolate(self.state,size=(32,64),mode='bilinear',align_corners=False)[:,None,:,None]
        return predict_increment(self.net,*args)+.02*bias

    @torch.no_grad()
    def issue(self,args,base):
        if self.pending is not None:raise ValueError('pending issue must be revealed')
        # Save physical H,B,source B, mean R, validity and clocks; no current label.
        self.pending=(tuple(v.detach() for v in args),base.detach())
        return base+self._increment(args)

    def reveal(self,y):
        if self.pending is None:raise ValueError('issue first')
        args,base=self.pending;self.pending=None
        if y.shape!=base.shape:raise ValueError('partial revelation')
        self.labels+=200
        if self.mode=='head' and not bool(args[4]):return 0
        with torch.enable_grad():
            loss=((y-(base+self._increment(args)))/.02).square().mean()
            self.opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in self.opt.param_groups for p in g['params']],2.)
            self.opt.step()
        self.steps+=1
        return 1

    def bytes(self):
        opt=sum(t.numel()*t.element_size() for state in self.opt.state.values() for t in state.values() if torch.is_tensor(t))
        params=sum(p.numel() for g in self.opt.param_groups for p in g['params'])
        return params,4*params+opt


def tune():
    a=w.read_json(OUT/'A0-freeze.json');curves=[];choices={}
    if a['adaptation']:
        va=Panel('selection')
        for seed in SEEDS:va.prep(seed)
        for mode in ('state','head','both'):
            grid=[(r,l) for r in ([.03,.15] if mode!='head' else [0.]) for l in ([1e-5,1e-4] if mode!='state' else [0.])]
            trials=[]
            for rate,lr in grid:
                scores=[]
                for seed in SEEDS:
                    err=[]
                    for i,(_,_,start,_) in enumerate(va.ids):
                        if not start:net=Online(seed,mode,rate,lr)
                        args=va.subset(slice(i,i+1))
                        z=net.issue(args,va.base[seed][i:i+1]);y=va.y[i:i+1]
                        err.append((z-y).double().square().mean());net.reveal(y)
                    scores.append(va.summary(torch.stack(err)))
                trials.append(np.mean(scores));curves.append(dict(mode=mode,state_lr=rate,head_lr=lr,validation=scores))
            choices[mode]=list(grid[int(np.argmin(trials))])
    w.save_json(OUT/'freeze.json',dict(A0=w.digest(OUT/'A0-freeze.json'),registry=w.digest(OUT/'registry.json'),
           choices=choices,validation=curves,reference=w.digest(OUT/'reference.json'),
           code={k:w.digest(HERE/k) for k in ['model.py','train.py','online.py','library.py','common.py']}))
    print('online frozen',choices,flush=True)


if __name__=='__main__':w.setup();tune()
