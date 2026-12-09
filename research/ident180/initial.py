"""A learned four-coordinate initial velocity state with one decoder per issue window."""
import sys
import torch.nn.functional as F
from research.protocol180.models import matrix,unpack
from .common import *

def design(x,mode):
    mean=x.mean(2)
    if mode=='mean':x=mean[:,:,None].expand_as(x)
    phase=torch.arange(20,device=x.device,dtype=x.dtype)+.5
    parts=[mean,x[:,:,-1]-mean]
    for n in (1,2):
        parts.append(((x-mean[:,:,None])*torch.cos(np.pi*n*phase/20)[None,None,:,None,None]).mean(2))
    v=torch.cat(parts,1)/.02
    neighborhood=F.unfold(F.pad(v,(1,1,1,1),mode='replicate'),kernel_size=3).transpose(1,2)
    return torch.cat([neighborhood,torch.ones_like(neighborhood[:,:,:1])],-1).reshape(-1,neighborhood.shape[-1]+1)

class State:
    def __init__(self,seed,mode,ck):
        self.parent=parent_model('A','A2-spectral',seed);self.mode=mode.split('_')[0]
        state=torch.load(ck,map_location='cuda')
        self.encoder=state['encoder'];self.decoder=state['decoder'];self.reset()
    def reset(self):self.code=None
    def delta(self,h,b,a,st,k):
        if self.code is None or self.mode=='current':
            self.code=design(h if self.mode=='current' else a,self.mode)@self.encoder
        return self.parent.delta(h,b,a,st,k)+.02*unpack(self.code@self.decoder[k])
    def update(self,*args):pass

@torch.no_grad()
def training(seed,modes):
    setup(seed);start=tick();torch.cuda.reset_peak_memory_stats()
    native=Native();base=parent_model('A','A2-spectral',seed)
    methods=set(m.split('_')[0] for m in modes)
    acc={m:[None]*9 for m in methods}
    for row in rows('train'):
        obs=observe(row);h=a=obs.h;st=torch.zeros_like(h);w=1/training_scales('A','train')[row['domain']]
        for k in range(9):
            b=native(h);c=base.delta(h,b,a,st,k);target=matrix((obs.label(k)-(b+c))/.02).double()
            for m in methods:
                x=design(h if m=='current' else a,m).double()
                g=(x.T@x)*(w/len(x));q=(x.T@target)*(w/len(x))
                old=acc[m][k];acc[m][k]=(g,q) if old is None else (old[0]+g,old[1]+q)
            h=b;st=c
    for mode in modes:
        m=mode.split('_')[0];G,Q=map(torch.stack,zip(*acc[m]));g=G.mean(0)
        ridge=.03*g.diagonal().mean();eye=torch.eye(len(g),device='cuda',dtype=g.dtype)
        lam,vec=torch.linalg.eigh(g+ridge*eye);white=(vec*lam.rsqrt())@vec.T
        target=Q.transpose(0,1).flatten(1);u=torch.linalg.svd(white@target,full_matrices=False)[0]
        E=white@u[:,:4] if not mode.endswith('_direct') else eye
        D=torch.linalg.solve(E.T@(G+ridge*eye)@E,E.T@Q)
        folder=parameters('A','state_'+mode,seed);folder.mkdir(exist_ok=True,parents=True)
        torch.save(dict(encoder=E.float().cpu(),decoder=D.float().cpu()),folder/'model.pt')
        save(folder/'fit.json',dict(seed=seed,mode=mode,rank=E.shape[1],ridge=ridge.item(),weight=digest(folder/'model.pt'),
             **cost(start,native.calls,train_blocks=9*len(rows('train')),updates=1,shared_bank=True)))

if __name__=='__main__':
    for seed in SEEDS:training(seed,sys.argv[1].split(','))
