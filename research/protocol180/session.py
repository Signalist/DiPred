"""Causal deployment on physical [1,2,20,32,64] blocks. No inter-method backbone cache."""
import math
import torch

SHAPE=(1,2,20,32,64)

class Session:
    def __init__(self,task,native,corrector,writeback=True,skip=None):
        if task not in ('A','B'):raise ValueError('task A or B required')
        self.task=task
        self.native=native
        self.model=corrector
        self.writeback=writeback
        self.skip=skip
        self.h=None

    def reset(self,initial,dt,first_time=0.0):
        if initial.shape!=SHAPE or not torch.isfinite(initial).all() or not math.isfinite(dt) or dt<=0:
            raise ValueError('finite complete H20 and positive dt required')
        self.h=initial.detach().clone()
        self.anchor=self.h.clone()
        self.dt=float(dt);self.first_time=float(first_time)
        self.k=0;self.pending=None;self.state=torch.zeros_like(self.h)
        self.R=self.E=None
        self.mature=[]
        self.model.reset()

    @torch.no_grad()
    def predict_block(self):
        if self.h is None or self.k>=9 or self.pending is not None:
            raise RuntimeError('reset first or reveal outstanding block')
        h=self.h
        b=self.native(h)
        d=self.model.delta(h,b,self.anchor,self.state,self.k)
        z=b if self.k==self.skip else b+d
        if z.shape!=SHAPE or not torch.isfinite(z).all():raise ValueError('invalid forecast')
        i=self.k; self.k+=1
        if self.task=='B':
            self.pending=(h,b.clone(),self.state,i,z.clone())
        else:
            self.h=(z if self.writeback else b).detach().clone()
            self.state=(z-b).detach().clone()
        return b.detach().clone(),z.detach().clone()

    def reveal(self,observed,*,last_frame,observed_through):
        if self.task!='B' or self.pending is None:
            raise RuntimeError('no reveal permitted')
        expected=20*(self.k+1)
        if last_frame!=expected or not math.isclose(observed_through,self.first_time+(expected-1)*self.dt,
                                                   abs_tol=self.dt*1e-3,rel_tol=0):
            raise ValueError('wrong frame index or maturity time')
        if observed.shape!=SHAPE or not torch.isfinite(observed).all():
            raise ValueError('expected complete finite Y20')
        h,b,state,i,z=self.pending;y=observed.detach().clone()
        self.R=y-b;self.E=y-z
        if self.k<9:
            self.model.update(h,b,self.anchor,state,i,y,z)
        self.state=self.R.clone()
        if getattr(self.model,'use_prefix',False):
            self.mature.extend([b,self.R])
            self.state=torch.cat([self.R]+self.mature,dim=2)
        self.h=y;self.pending=None
