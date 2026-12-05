"""Single-file deployment helper for the six tested centered linear estimators."""
from .design import Design,OutputLinear,block,gpu
from .estimate import config,Memory,solve
from .data import OUT,w,SCALE
import torch
import numpy as np


class Calibrator:
    def __init__(self,method,seed,lock=None):
        lock=w.read_json(OUT/'freeze.json') if lock is None else lock
        self.diag,self.ret,self.kind=config(method,lock,seed)
        self.nets={'linear':OutputLinear(False)}
        self.reset()

    def reset(self):
        self.memory=Memory();self.state=np.zeros((2,8));self.pending=None

    @torch.no_grad()
    def issue(self,args,ref):
        if self.pending is not None:raise RuntimeError('Previous 200-frame label is pending')
        if tuple(ref.shape)!=(1,10,2,20,32,64):raise ValueError('Expected one 200-frame u/v window')
        self.pending=Design(args,ref,self.nets,False)
        state=torch.as_tensor(self.state,device=ref.device)
        return block(self.pending.ref+SCALE*self.pending.delta(state))

    @torch.no_grad()
    def reveal(self,y):
        if self.pending is None:raise RuntimeError('Issue a window before reveal')
        if tuple(y.shape)!=(1,10,2,20,32,64):raise ValueError('Only a complete 200-frame label can update the estimate')
        f=self.pending.facts(y)
        g,h=f['G'],f['h']
        if any(self.ret):g,h=self.memory.update(g,h,self.ret)
        self.state=solve(g,h,self.diag,self.kind);self.pending=None
        return self.state.copy()
