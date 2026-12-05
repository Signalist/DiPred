"""Ridge solves with identity-centered residuals, and discounted sufficient statistics."""
import numpy as np
from .design import PULL


def precision(lm,lv):
    return np.broadcast_to(np.array([lm]*7+[lv],dtype=float),(2,8)).copy()


def solve(g,h,diag,kind='separate'):
    if kind=='transported':p=.1*PULL/8
    else:p=np.eye(8)*np.asarray(diag)[...,None,:]/8
    a=g+p
    l=np.linalg.cholesky(a)
    z=np.linalg.solve(l.swapaxes(-2,-1),np.linalg.solve(l,h[...,None]))[...,0]
    if kind=='mean':z[...,7]=0.
    if kind=='gain':z[...,:7]=0.
    return z


class Memory:
    def __init__(self):self.g=None;self.h=None
    def update(self,g,h,ret):
        if self.g is None:self.g=g.copy();self.h=h.copy()
        else:
            a=np.array([ret[0]]*7+[ret[1]])
            self.g=self.g*a+(1-a)*g;self.h=self.h*a+(1-a)*h
        return self.g,self.h


def config(name,lock,seed):
    if name=='transported':return precision(.1,.1),(0,0),'transported'
    if name=='prior':return np.array(lock['learned'][str(seed)]),(0,0),'separate'
    m,v=lock['fixed'][name]
    return precision(m,v),lock['retention'] if name=='recursive' else (0,0),name


def loss(g,h,e,z):
    return (e-2*(h*z).sum(-1)+(z*(g@z[...,None])[...,0]).sum(-1)).mean(-1)*.02**2
