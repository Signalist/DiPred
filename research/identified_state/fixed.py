import torch
from torch.nn import functional as F
from .core import *
from .model import identify


class Grid:
    def __init__(self):
        eye=torch.eye(32,device=w.DEVICE,dtype=torch.float64).reshape(32,1,4,8)
        maps=F.interpolate(eye,size=(32,64),mode='bilinear',align_corners=False).reshape(32,-1).T
        self.u=torch.block_diag(maps,maps)
        self.g=self.u.T@self.u/self.u.size(0)
    def rhs(self,e):
        return e.double().mean(1)@self.u/self.u.size(0)
    def apply(self,z):
        return (z@self.u.T)[:,None].expand(-1,200,-1).float()


def cg(g,h,lam,prior):
    n=len(h);a=g+torch.eye(n,device=g.device,dtype=g.dtype)*(lam/n)
    rhs=h+lam/n*prior;x=prior.clone();res=rhs-a@x;direc=res.clone();rr=res.dot(res)
    bound=max(float(rr)*1e-16,1e-28);steps=0
    for steps in range(65):
        if float(rr)<=bound or steps==64:break
        ap=a@direc;alpha=rr/direc.dot(ap);x=x+alpha*direc;res=res-alpha*ap
        nr=res.dot(res);direc=res+(nr/rr)*direc;rr=nr
    return x,steps,float(rr.sqrt())


def update(grid,h,prior,mode,lam):
    if mode in ('cg','cgRidge'):
        return cg(grid.g,h,0. if mode=='cg' else lam,prior)
    p=prior if mode!='gridZero' else torch.zeros_like(prior)
    l=0. if mode=='unregularized' else lam
    z=identify(grid.g[None],h[None],l,p[None])[0]
    return z,1,float(((grid.g@z-h)+(l/len(z))*(z-p)).norm())


def tune():
    grid=Grid();trials=[];rows=[]
    for seed in SEEDS:
        p=Panel('selection',seed);hh=grid.rhs(p.e);e0=p.e.double().square().mean((1,2))
        for lam in (0.,.01,.1,1.,10.):
            mse=[]
            for i,r in enumerate(p.ids):
                if not r[2]:z=torch.zeros(64,device=w.DEVICE,dtype=torch.float64)
                def obj(state):return float((e0[i]-2*state.dot(hh[i])+state.dot(grid.g@state))*SCALE**2)
                before=obj(z);new,_,_=update(grid,hh[i],z,'grid',lam);after=obj(new);mse.append(before)
                rows.append(dict(seed=seed,file=r[0],start=r[2],ridge=lam,issued=before,fit=after))
                z=new
            trials.append(dict(seed=seed,ridge=lam,mse=p.balanced(mse)))
    vals=pd.DataFrame(trials).groupby('ridge').mse.mean()
    w.save_json(OUT/'grid.json',dict(ridge=float(vals.idxmin()),trials=trials))
    pd.DataFrame(rows).to_csv(OUT/'grid-selection.csv',index=False)
    print('grid',vals.to_dict(),flush=True)


if __name__=='__main__':w.setup();tune()
