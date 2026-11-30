"""Conditional block samples of unresolved signed errors. Each member advances its own state."""
import argparse
import json

import torch

from analog import Templates,features
from correct import stage
from flow import ROOT,RESULTS,Native,blocks,cases,fields,records,zero

BANK=ROOT/'models'/'motion_bank.pt'
WEIGHTS=ROOT/'models'/'motion_center.pt'


def build(native):
    bank=Templates()
    w=torch.load(ROOT/'models'/'analogsplit_s20_seed42_r1.pt',map_location='cuda')
    retained=[]
    latent,spatial=[],[]
    for origin in [20,60]:
        rows=cases('train',[origin],400)
        assert [r['file'] for r in rows]==[r['file'] for r in records('train')]
        lt,sp=[],[]
        for i in range(0,len(rows),6):
            batch=rows[i:i+6]
            init=fields(batch,0,20)
            y=fields(batch,20,400)
            ctx=bank.context(init,[r['group'] for r in batch])
            def mean_action(init,h,b,t):
                f=features('analogsplit',ctx,init,h,b,bank)
                return torch.einsum('bctyxk,ck->bctyx',f,w[stage(t)])
            lblock,sblock=[],[]
            for t,h,b,q in blocks(native,init,400,20,mean_action):
                e=y[:,:,t:t+20]-q
                e=e-e.mean(2,keepdim=True)
                mat=e.transpose(1,2).reshape(len(e),20,-1)/ctx[-1][:,None,None]
                gram=(mat@mat.transpose(1,2)).double().cpu()
                eig,vec=torch.linalg.eigh(gram)
                vec=vec[:,:,-4:].float().cuda()
                coef=vec.transpose(1,2)@mat
                retained.extend((eig[:,-4:].sum(1)/eig.sum(1)).tolist())
                lblock.append(vec.half().cpu())
                sblock.append(coef.half().cpu())
            lt.append(torch.stack(lblock,1))
            sp.append(torch.stack(sblock,1))
        latent.append(torch.cat(lt))
        spatial.append(torch.cat(sp))
    torch.save(dict(basis=torch.stack(latent),coeff=torch.stack(spatial)),BANK)
    (RESULTS/'motion_bank.json').write_text(json.dumps(dict(origins=[20,60],rank=4,blocks=len(retained),
                mean_retained=sum(retained)/len(retained),size=BANK.stat().st_size),indent=2)+'\n')


class Sampler:
    def __init__(self):
        self.bank=Templates()
        saved=torch.load(BANK,map_location='cuda')
        self.temporal,self.spatial=saved['basis'],saved['coeff']

    def episode(self,init,seed,exclude=None):
        ctx=self.bank.context(init,exclude)
        idx,alpha,ratio,mu,speed=ctx
        rng=torch.Generator(device=init.device).manual_seed(seed)
        donor=idx.gather(1,torch.multinomial(alpha,1,generator=rng))[:,0]
        origin=torch.randint(2,(len(init),),device=init.device,generator=rng)
        return ctx,donor,origin

    def innovation(self,ep,t,order,seed):
        ctx,donor,origin=ep
        j=t//20
        if j>=self.temporal.size(2):
            raise ValueError('Conditional error bank supports 400 forecast frames.')
        u=self.temporal[origin,donor,j].float()
        v=self.spatial[origin,donor,j].float()
        if order=='resperm':
            g=torch.Generator(device=u.device).manual_seed(seed+10007*j)
            perm=torch.rand((len(u),20),generator=g,device=u.device).argsort(1)
            u=u.gather(1,perm[:,:,None].expand_as(u))
        a=(u@v).reshape(len(u),20,2,32,64).transpose(1,2)
        return a*ctx[-1][:,None,None,None,None]


class Path:
    def __init__(self,arm,seed,sampler=None):
        self.kind=arm
        self.seed=seed
        self.sampler=Sampler() if sampler is None else sampler
        self.w=torch.load(WEIGHTS,map_location='cuda')
        self.count=0

    def __call__(self,init,h,b,t):
        if t==0:
            self.current_seed=self.seed+65537*self.count
            self.count+=1
            self.ep=self.sampler.episode(init,self.current_seed)
        f=features('analogsplit',self.ep[0],init,h,b,self.sampler.bank)
        mean=torch.einsum('bctyxk,ck->bctyx',f,self.w[stage(t)])
        if self.kind=='rescenter':
            return mean
        return mean+self.sampler.innovation(self.ep,t,self.kind,self.current_seed)


def fit(native):
    sampler=Sampler()
    rows=cases('train',[20,240],200)
    w=torch.load(ROOT/'models'/'analogsplit_s20_seed42_r1.pt',map_location='cuda')
    stats={}
    for i in range(0,len(rows),6):
        batch=rows[i:i+6]
        init=fields(batch,0,20)
        y=fields(batch,20,200)
        ep=sampler.episode(init,481+i,[r['group'] for r in batch])
        for kind in ['rescenter','resordered','resperm']:
            def action(init,h,b,t):
                f=features('analogsplit',ep[0],init,h,b,sampler.bank)
                mean=torch.einsum('bctyxk,ck->bctyx',f,w[stage(t)])
                return mean if kind=='rescenter' else mean+sampler.innovation(ep,t,kind,481+i)
            for t,h,b,q in blocks(native,init,200,20,action):
                f=features('analogsplit',ep[0],init,h,b,sampler.bank)
                z=f.transpose(0,1).reshape(2,-1,f.size(-1)).double()
                r=(y[:,:,t:t+20]-b).transpose(0,1).reshape(2,-1,1).double()
                s=stage(t)
                gram,rhs=z.transpose(1,2)@z,z.transpose(1,2)@r
                if s not in stats:
                    stats[s]=[gram,rhs]
                else:
                    stats[s][0]+=gram
                    stats[s][1]+=rhs
    ws=[]
    for s in range(3):
        g,r=stats[s]
        ridge=g.diagonal(dim1=-1,dim2=-2).mean(-1)*.002
        ws.append(torch.linalg.solve(g+ridge[:,None,None]*torch.eye(g.size(-1),device=g.device),r).squeeze(-1))
    torch.save(torch.stack(ws).float().cpu(),WEIGHTS)


if __name__=='__main__':
    with torch.no_grad():
        native=Native()
        build(native)
        fit(native)
