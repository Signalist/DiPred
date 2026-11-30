"""Conditional simulation in the current block's field reference, with a training-estimated lag gain."""
import torch
from analog import features
from correct import stage
from flow import ROOT,Native,blocks,cases,fields
from motion_bank import Sampler,Path,WEIGHTS

BRIDGE=ROOT/'models'/'boundary_gain.pt'


def backward(field):
    return 2*field[:,:,0]-field[:,:,1]


def estimate():
    native=Native()
    sampler=Sampler()
    bank=sampler.bank
    w=torch.load(ROOT/'models'/'analogsplit_s20_seed42_r1.pt',map_location='cuda')
    numer=torch.zeros(3,2,20,device='cuda',dtype=torch.float64)
    denom=torch.zeros(3,2,1,device='cuda',dtype=torch.float64)
    prefields=[]
    for o,origin in enumerate([20,60]):
        rows=cases('train',[origin],400)
        pre=[]
        for i in range(0,len(rows),6):
            batch=rows[i:i+6]
            init=fields(batch,0,20)
            y=fields(batch,20,400)
            ep=bank.context(init,[r['group'] for r in batch])
            def act(init,h,b,t):
                f=features('analogsplit',ep,init,h,b,bank)
                return torch.einsum('bctyxk,ck->bctyx',f,w[stage(t)])
            vals=[]
            for t,h,b,q in blocks(native,init,400,20,act):
                e=y[:,:,t:t+20]-q
                prior=init[:,:,-1] if t==0 else y[:,:,t-1]
                anchor=(prior-backward(q)-e.mean(2))/ep[-1][:,None,None,None]
                j=t//20
                u=sampler.temporal[o,i:i+len(batch),j].float()
                v=sampler.spatial[o,i:i+len(batch),j].float()
                z=(u@v).reshape(len(batch),20,2,32,64).transpose(1,2)
                s=stage(t)
                numer[s]+=(z*anchor[:,:,None]).sum((0,3,4)).double()
                denom[s]+=anchor.square().sum((0,2,3)).double()[:,None]
                vals.append(anchor.half().cpu())
            pre.append(torch.stack(vals,1))
        prefields.append(torch.cat(pre))
    k=(numer/denom.clamp_min(1e-15)).float()
    torch.save(dict(gain=k.cpu(),prior=torch.stack(prefields)),BRIDGE)
    print(k[:,:,0].tolist(),k[:,:,-1].tolist(),flush=True)


def bridge_term(h,center,ep,t,boundary):
    ctx,donor,origin=ep
    e0=boundary['prior'][origin,donor,t//20].float()*ctx[-1][:,None,None,None]
    discrepancy=h[:,:,-1]-backward(center)-e0
    return boundary['gain'][stage(t)][None,:,:,None,None]*discrepancy[:,:,None]


class Bridged(Path):
    def __init__(self,arm,seed,sampler=None):
        super().__init__(arm,seed,sampler)
        self.boundary=torch.load(BRIDGE,map_location='cuda')
        self.w=torch.load(ROOT/'models'/'bridge_center.pt',map_location='cuda')
    def __call__(self,init,h,b,t):
        if t==0:
            self.current_seed=self.seed+65537*self.count
            self.count+=1
            self.ep=self.sampler.episode(init,self.current_seed)
        f=features('analogsplit',self.ep[0],init,h,b,self.sampler.bank)
        r=torch.einsum('bctyxk,ck->bctyx',f,self.w[stage(t)])
        order='resperm' if self.kind=='bridgeperm' else 'resordered'
        inc=self.sampler.innovation(self.ep,t,order,self.current_seed)
        if self.kind=='bridgeoff':
            return r+inc
        return r+inc+bridge_term(h,b+r,self.ep,t,self.boundary)


def refit():
    # Keep one shared center for bridge, no-bridge and shuffled arms. Include each policy's own inputs.
    native=Native()
    sampler=Sampler()
    boundary=torch.load(BRIDGE,map_location='cuda')
    w=torch.load(WEIGHTS,map_location='cuda')
    rows=cases('train',[20,240],200)
    stats={}
    for i in range(0,len(rows),6):
        batch=rows[i:i+6]
        init=fields(batch,0,20)
        y=fields(batch,20,200)
        ep=sampler.episode(init,481+i,[r['group'] for r in batch])
        for kind in ('bridgeoff','bridgeon','bridgeperm'):
            def act(init,h,b,t):
                f=features('analogsplit',ep[0],init,h,b,sampler.bank)
                r=torch.einsum('bctyxk,ck->bctyx',f,w[stage(t)])
                e=sampler.innovation(ep,t,'resperm' if kind=='bridgeperm' else 'resordered',481+i)
                return r+e+(bridge_term(h,b+r,ep,t,boundary) if kind!='bridgeoff' else 0.)
            for t,h,b,q in blocks(native,init,200,20,act):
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
    torch.save(torch.stack(ws).float().cpu(),ROOT/'models'/'bridge_center.pt')


if __name__=='__main__':
    with torch.no_grad():
        estimate()
        refit()
