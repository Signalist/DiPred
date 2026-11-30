"""Strong stationary control using the same inferred flow class and initial observations."""
import torch

from analog import Templates
from correct import lowpass,stage
from flow import ROOT, Native, cases, fields


def design(i,mu):
    im=i.mean(2,keepdim=True)
    return torch.stack([im-mu,lowpass(im-mu),lowpass(mu)-mu],-1)


class Equilibrium:
    def __init__(self):
        self.bank=Templates()
        self.w=torch.load(ROOT/'models'/'equilibrium.pt',map_location='cuda')
    def __call__(self,i,h,b,t):
        if t==0:
            self.mu=self.bank.context(i)[3]
            self.f=design(i,self.mu)
        p=self.mu+torch.einsum('bctyxk,ck->bctyx',self.f,self.w[stage(t)])
        return p-b


def fit():
    bank=Templates()
    rows=cases('train',[20,240],200)
    stats={}
    for i in range(0,len(rows),6):
        batch=rows[i:i+6]
        init=fields(batch,0,20)
        mu=bank.context(init,[r['group'] for r in batch])[3]
        z=design(init,mu).transpose(0,1).reshape(2,-1,3).double()
        truth=fields(batch,20,200)
        for t in range(0,200,20):
            y=(truth[:,:,t:t+20].mean(2,keepdim=True)-mu).transpose(0,1).reshape(2,-1,1).double()
            s=stage(t)
            if s not in stats:
                stats[s]=[z.transpose(1,2)@z,z.transpose(1,2)@y]
            else:
                stats[s][0]+=z.transpose(1,2)@z
                stats[s][1]+=z.transpose(1,2)@y
    ws=[]
    for s in range(3):
        g,r=stats[s]
        ridge=g.diagonal(dim1=-1,dim2=-2).mean(-1)*.002
        ws.append(torch.linalg.solve(g+ridge[:,None,None]*torch.eye(3,device=g.device),r).squeeze(-1))
    torch.save(torch.stack(ws).float().cpu(),ROOT/'models'/'equilibrium.pt')


if __name__=='__main__':
    with torch.no_grad():
        Native()
        fit()
