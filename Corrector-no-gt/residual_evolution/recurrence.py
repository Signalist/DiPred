"""Conditional recursion of the *predicted remaining correction* relative to the current background release."""
import pandas as pd
import torch
from flow import Native, fields
from spatial_subspace.common import Background, batches
from .core import OUT, WEIGHTS
from .propagate import ModalMemory, accumulate, regress, stage

ARMS=('direct','within','rebased','scrambled','smooth','locked')


class Recurrence:
    def __init__(self,arm,rho,weights):
        self.arm,self.rho,self.weights=arm,rho,weights
    @classmethod
    def load(cls,arm):
        values=torch.load(WEIGHTS/f'ar_{arm}.pt',map_location='cuda')
        return cls(arm,values['rho'],values['weights'])
    def initialize(self,x,mu,horizon):
        self.memory=ModalMemory(x,mu,horizon)
        self.last_mode=x[:,:,-1:]-mu
    def inputs(self,x,h,b,t,mu,c):
        p=b+c
        z=self.memory.sequence('ordered',h,t)
        dz=z-torch.cat([self.last_mode,z[:,:,:-1]],2)
        self.last_mode=z[:,:,-1:]
        if self.arm=='scrambled':
            dz=dz[:,:,self.memory.perm]
        pm=p.mean(2,keepdim=True)
        raw=[mu-p,x.mean(2,keepdim=True)-mu,p-pm,z.mean(2,keepdim=True),dz]
        f=torch.stack([v.expand_as(p) for v in raw],-1)
        init=h[:,:,-1:] if self.arm in ('rebased','locked','scrambled') else p[:,:,:1]
        shift=torch.cat([init,p[:,:,:-1]],2)-p
        rho=self.rho[stage(t)].view(1,-1,1,1,1)
        if self.arm=='direct':rho=torch.zeros_like(rho)
        if self.arm=='smooth':shift=torch.zeros_like(shift)
        return f,shift,rho

    def design(self,f,shift,rho):
        fs,offset=[],[]
        prev=torch.zeros_like(f[:,:,0])
        off=torch.zeros_like(shift[:,:,0])
        for j in range(20):
            prev=rho[:,:,0,...,None]*prev+f[:,:,j]
            off=rho[:,:,0]*(off+shift[:,:,j])
            fs.append(prev)
            offset.append(off)
        fs,offset=torch.stack(fs,2),torch.stack(offset,2)
        if self.arm=='locked':
            fs=fs-fs.mean(2,keepdim=True)
            offset=offset-offset.mean(2,keepdim=True)
        return fs,offset

    def predict(self,f,shift,rho,t,teacher=None):
        drive=torch.einsum('bctyxk,ck->bctyx',f,self.weights[stage(t)])
        prev=torch.zeros_like(drive[:,:,0])
        path=[]
        for j in range(20):
            if teacher is not None and j>0:prev=teacher[:,:,j-1]
            prev=drive[:,:,j]+rho[:,:,0]*(prev+shift[:,:,j])
            path.append(prev)
        pred=torch.stack(path,2)
        return pred-pred.mean(2,keepdim=True) if self.arm=='locked' else pred
    def __call__(self,x,h,b,t,mu,c):
        return c+self.predict(*self.inputs(x,h,b,t,mu,c),t)


@torch.no_grad()
def train():
    native,bg=Native(),Background()
    data=[]
    cross=torch.zeros(3,2,2,dtype=torch.float64,device='cuda')
    for rows,x in batches('train',[20,240],200):
        mu=bg.memory(x,[r['group'] for r in rows]);y=fields(rows,20,200)
        data.append((x,mu,y))
        h=x
        for t in range(0,200,20):
            b=native(h);c=bg.correction(x,h,b,t,mu);h=(b+c).contiguous()
            e=y[:,:,t:t+20]-h
            e=e-e.mean(2,keepdim=True)
            cross[stage(t),:,0]+=(e[:,:,1:]*e[:,:,:-1]).double().sum((0,2,3,4))
            cross[stage(t),:,1]+=e[:,:,:-1].double().square().sum((0,2,3,4))
    rho=(cross[:,:,0]/cross[:,:,1]).clamp(0,.98).float()
    for arm in ARMS:
        model=Recurrence(arm,rho,torch.zeros(3,2,5,device='cuda'))
        stats=[torch.zeros(3,2,5,5,device='cuda',dtype=torch.float64),torch.zeros(3,2,5,device='cuda',dtype=torch.float64)]
        for rnd in range(2):
            for x,mu,y in data:
                model.initialize(x,mu,200);h=x
                for t in range(0,200,20):
                    b=native(h);c=bg.correction(x,h,b,t,mu)
                    f,shift,r=model.inputs(x,h,b,t,mu,c)
                    design,offset=model.design(f,shift,r)
                    accumulate(stats,design,y[:,:,t:t+20]-b-c-offset,t)
                    d=model.predict(f,shift,r,t)
                    assert torch.allclose(d,torch.einsum('bctyxk,ck->bctyx',design,model.weights[stage(t)])+offset,
                                          atol=2e-6,rtol=2e-5)
                    h=(b+c+(d if rnd else 0.)).contiguous()
            model.weights=regress(stats)
        torch.save(dict(rho=rho.cpu(),weights=model.weights.cpu()),WEIGHTS/f'ar_{arm}.pt')
        print(arm,flush=True)


@torch.no_grad()
def probe():
    native,bg=Native(),Background()
    out=[]
    for arm in ['direct','within','rebased','scrambled','smooth','locked']:
        model=Recurrence.load(arm)
        for rows,x in batches('development',[400,40],200):
            mu=bg.memory(x)
            model.initialize(x,mu,200);h=x
            path=[]
            for t in range(0,200,20):
                b=native(h);c=bg.correction(x,h,b,t,mu)
                f,s,r=model.inputs(x,h,b,t,mu,c);d=model.predict(f,s,r,t)
                path.append((f,s,r,d,b+c))
                h=(b+c+d).contiguous()
            y=fields(rows,20,200)
            for j,(f,s,r,d,p) in enumerate(path):
                t=j*20;target=y[:,:,t:t+20]-p
                teacher=model.predict(f,s,r,t,target)
                metrics=torch.stack([(q-target).square().mean((1,3,4)) for q in (d,teacher)],-1).cpu().numpy()
                for row,v in zip(rows,metrics):
                    for lead,(own,tf) in enumerate(v,1):
                        out.append(dict(file=row['file'],group=row['group'],start=row['start'],first=t+1,
                                        lead=lead,arm=arm,own_mse=own,teacher_mse=tf))
    pd.DataFrame(out).to_csv(OUT/'ar_teacher.csv.gz',index=False)


if __name__=='__main__':
    train()
    probe()
