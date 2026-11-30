"""Signed transport of a residual state around a physical background, with trained error readouts."""
import argparse
import torch
from .core import WEIGHTS

RANK=8
ARMS=('ordered','reversed','shuffle','shared','diagonal','blockreset','reencode','bridge','meanlock','parity','even','null','paritylock','evenlock')


class ModalMemory:
    def __init__(self,x,background,horizon,rank=RANK):
        # Fit on the 20 available physical states; the reference field is kept fixed across releases.
        self.background=background
        n,channels,_,height,width=x.shape
        self.shape=(n,channels,height,width)
        z=(x-background).transpose(1,2).reshape(n,20,-1).double()
        vals,left=torch.linalg.eigh((z@z.transpose(-1,-2)).cpu())
        vals,left=vals[:,-rank:].to(z),left[:,:,-rank:].to(z)
        usable=vals>vals[:,-1:].clamp_min(1e-20)*1e-7
        basis=(z.transpose(1,2)@left)*usable[:,None,:]/vals.clamp_min(1e-15).sqrt()[:,None,:]
        self.basis=basis
        self.initial=z@basis
        cross=self.initial[:,:-1].transpose(1,2) @ self.initial[:,1:]
        eye=torch.eye(rank,device=x.device,dtype=cross.dtype)
        strength=1e-7*vals[:,-1:].clamp_min(1e-20)
        u,_,vh=torch.linalg.svd((cross+strength[:,:,None]*eye).cpu())
        self.step=(u@vh).to(z)
        self.perm=torch.randperm(20,generator=torch.Generator().manual_seed(872)).to(x.device)
        self.paths={}
        self.horizon=horizon

    def advance(self,state,matrix,length):
        states=[]
        for _ in range(length):
            state=state@matrix
            states.append(state)
        return torch.cat(states,1)

    def sequence(self,arm,history,t):
        if arm=='diagonal':
            coef=self.initial
        elif arm=='reencode':
            last=(history[:,:,-1]-self.background[:,:,0]).flatten(1).double()
            coef=self.advance(last[:,None]@self.basis,self.step,20)
        else:
            rev=arm=='reversed'
            if rev not in self.paths:
                self.paths[rev]=self.advance(self.initial[:,-1:],self.step.transpose(1,2) if rev else self.step,self.horizon)
            begin=0 if arm=='blockreset' else t
            coef=self.paths[rev][:,begin:begin+20]
            if arm=='shuffle':
                coef=coef[:,self.perm]
            if arm=='shared':
                coef=coef.mean(1,keepdim=True).expand(-1,20,-1)
        n,c,h,w=self.shape
        return (coef@self.basis.transpose(1,2)).reshape(n,20,c,h,w).transpose(1,2).float()


def stage(t):
    return 0 if t==0 else 1 if t<60 else 2


class Model:
    def __init__(self,arm,weights):
        self.arm=arm
        self.weights=weights
    @classmethod
    def load(cls,arm,seed):
        return cls(arm,torch.load(WEIGHTS/f'prop_{arm}_{seed}.pt',map_location='cuda'))
    def initialize(self,x,mu,horizon):
        self.memory=ModalMemory(x,mu,horizon)
    def features(self,x,h,b,t,mu,c):
        a=b+c
        parity=self.arm in ('parity','even','null','paritylock','evenlock')
        z=self.memory.sequence(self.arm,h,t)
        if parity:
            reverse=self.memory.sequence('reversed',h,t)
            odd=(z-reverse)*.5
            z=(z+reverse)*.5
            if self.arm in ('even','evenlock'):
                odd=torch.zeros_like(odd)
            elif self.arm=='null':
                odd=odd[:,:,self.memory.perm]
        bm=a.mean(2,keepdim=True)
        zm=z.mean(2,keepdim=True)
        vals=[mu-bm,x.mean(2,keepdim=True)-mu,zm,z-zm,a-bm]
        if parity:
            oddmean=odd.mean(2,keepdim=True)
            vals.extend([oddmean,odd-oddmean])
        if self.arm=='bridge':
            reference=2*a[:,:,:1]-a[:,:,1:2]
            fade=torch.exp(-torch.arange(20,device=a.device,dtype=a.dtype)/4).reshape(1,1,-1,1,1)
            vals.append((h[:,:,-1:]-reference)*fade)
        if self.arm.endswith('lock'):
            vals=[v-v.mean(2,keepdim=True) for v in vals]
        return torch.stack([v.expand_as(b) for v in vals],-1)
    def __call__(self,x,h,b,t,mu,c):
        f=self.features(x,h,b,t,mu,c)
        return c+torch.einsum('bctyxk,ck->bctyx',f,self.weights[stage(t)])


def regress(stats):
    xx,xy=stats
    # Relative per-feature whitening protects weak dynamic columns; null columns keep zero weights.
    scale=xx.diagonal(dim1=-2,dim2=-1).clamp_min(1e-12).sqrt()
    normal=xx/(scale[...,None]*scale[...,None,:])
    eye=torch.eye(xx.size(-1),device=xx.device,dtype=xx.dtype)
    w=torch.linalg.solve(normal+1e-3*eye,(xy/scale).unsqueeze(-1)).squeeze(-1)/scale
    return w.float()


def accumulate(stats,f,residual,t):
    for ch in range(f.size(1)):
        design=f[:,ch].reshape(-1,f.size(-1)).double()
        target=residual[:,ch].reshape(-1,1).double()
        stats[0][stage(t),ch]+=design.T@design
        stats[1][stage(t),ch]+=(design.T@target)[:,0]


@torch.no_grad()
def train(arms):
    from flow import Native, fields
    from spatial_subspace.common import Background, batches
    native,bg=Native(),Background()
    data=[]
    for rows,x in batches('train',[20,240],200):
        mu=bg.memory(x,[r['group'] for r in rows])
        data.append((x,mu,fields(rows,20,200)))
    for arm in arms:
        k=7 if arm in ('parity','even','null','paritylock','evenlock') else 6 if arm=='bridge' else 5
        model=Model(arm,torch.zeros(3,2,k,device='cuda'))
        stats=[torch.zeros(3,2,k,k,device='cuda',dtype=torch.float64),torch.zeros(3,2,k,device='cuda',dtype=torch.float64)]
        for _ in range(2):
            for x,mu,y in data:
                model.initialize(x,mu,200)
                h=x
                for t in range(0,200,20):
                    b=native(h)
                    c=bg.correction(x,h,b,t,mu)
                    f=model.features(x,h,b,t,mu,c)
                    accumulate(stats,f,y[:,:,t:t+20]-b-c,t)
                    h=(b+c+torch.einsum('bctyxk,ck->bctyx',f,model.weights[stage(t)])).contiguous()
            model.weights=regress(stats)
        torch.save(model.weights.cpu(),WEIGHTS/f'prop_{arm}_42.pt')
        print(arm,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    train(p.parse_args().arms)
