"""One frozen forecast from the physical history available at issue time."""
from pathlib import Path
import torch
from research.long_residual_innovation.core import Engine, load_net_fit
from .register import read, ROOT

class Bases:
    def __init__(self):
        self.e = Engine(42)
        self.long_heads = {k:load_net_fit(k,42) for k in ('free_fresh','split')}
        self.engines = {42:self.e}
        self.extra_heads = {}
        self.aff = {}
        self.legacy = None

    @torch.no_grad()
    def issue(self, method, x, h, j):
        if method.endswith('_reset'):
            method = method[:-6]
            x,j = h,0
        import re
        match=re.fullmatch(r'(.+)_s(42|7|109)',method)
        if match:
            kind,seed=match.group(1),int(match.group(2))
            if seed not in self.engines:self.engines[seed]=Engine(seed)
            key=(kind,seed)
            if kind in ('free_fresh','split','strong_free','strong_split','corr_refit') and key not in self.extra_heads:
                self.extra_heads[key]=load_net_fit(kind,seed)
            return self.engines[seed].step(x,h,j,kind,self.extra_heads.get(key))[-1]
        if method.startswith('affine'):
            if method not in self.aff:
                from predict_prefix import Predictor
                self.aff[method] = Predictor(method)
            return self.aff[method](h.contiguous())
        return self.e.step(x, h, j, method, self.long_heads.get(method))[-1]

    def stack(self, n, mode):
        from research.causal_amplitude.adapt import Stream
        from .legacy_scale import legacy
        from research.reset_innovation.common import previous, LinearHead
        from research.realized_gain.controller import Control
        if self.legacy is None:
            self.legacy = legacy(), LinearHead(previous('dipred')).cuda(), read(ROOT/'research/realized_gain/results/lock.json')
        m, head, lock = self.legacy
        return Stack(self,mode,head,[Stream(m,{'P1':('full3',.1),'P2':('direct_free',.1)}) for _ in range(n)],[Control(lock) for _ in range(n)])

class Stack:
    def __init__(self, base, mode, head, streams, controls):
        self.mode = mode
        self.base,self.head,self.streams,self.controls = base,head,streams,controls
        self.prev = None

    @torch.no_grad()
    def issue(self,h):
        from research.realized_gain.common import issue_moments, context
        b = self.base.e.native(h.contiguous())
        out = []
        self.pending = []
        for i,(s,c) in enumerate(zip(self.streams,self.controls)):
            x, raw = h[i:i+1],b[i:i+1]
            p = raw if self.prev is None else raw+self.head(x,raw,(x-self.prev[i:i+1])[:,None],None)
            v = s.issue(x,raw,p)
            fields = torch.cat([p,v['P1'],v['P2']])
            d,q = issue_moments(fields)
            w = c.issue(context(x),q)['stack']
            combined = (p+w[0]*d[0]+w[1]*d[1]).float()
            out.append({'stack':combined,'P0':p,**v}[self.mode])
            self.pending.append((fields,d))
        self.prev = b
        return torch.cat(out)

    @torch.no_grad()
    def reveal(self,y):
        from research.realized_gain.common import reveal_moments
        for i,(s,c,(p,d)) in enumerate(zip(self.streams,self.controls,self.pending)):
            a,_ = reveal_moments(p,d,y[i:i+1])
            s.reveal(y[i:i+1]); c.reveal(a)
        self.pending = []
