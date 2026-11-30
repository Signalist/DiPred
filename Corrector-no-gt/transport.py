"""Progressive backtracing of initialization anomalies on the measured finite PIV crop."""
import argparse

import torch
import torch.nn.functional as F

from analog import Templates
from correct import lowpass,stage
from flow import RESULTS, ROOT, Native, blocks, cases, fields, table


def trace(init,horizon):
    n,_,_,ny,nx=init.shape
    mu=init.mean(2)
    z=init-mu[:,:,None]
    mid=(z[:,:,1:]+z[:,:,:-1])*.5
    change=z.diff(dim=2)[:,:,:,1:-1,1:-1]
    dx=.5*(mid[:,:,:,1:-1,2:]-mid[:,:,:,1:-1,:-2])
    dy=.5*(mid[:,:,:,2:,1:-1]-mid[:,:,:,:-2,1:-1])
    u=mu[:,0:1,None,1:-1,1:-1]
    v=mu[:,1:2,None,1:-1,1:-1]
    # Positive physical vertical velocity points towards decreasing row index.
    g=u*dx-v*dy
    gain=-(g*change).sum((1,2,3,4))/g.square().sum((1,2,3,4)).clamp_min(1e-12)
    scale=init.new_tensor([2/(nx-1),-2/(ny-1)]).reshape(1,2,1,1)
    vel=mu*gain[:,None,None,None]*scale
    yy,xx=torch.meshgrid(torch.linspace(-1,1,ny,device=init.device),torch.linspace(-1,1,nx,device=init.device),indexing='ij')
    grid=torch.stack([xx,yy],dim=-1)[None].expand(n,-1,-1,-1)
    alive=torch.ones((n,1,ny,nx),device=init.device,dtype=torch.bool)
    out=[]
    coverage=[]
    # Mean of the last three initial fields traced to a common physical time.
    queue=[]
    for k in range(1,horizon+3):
        step=F.grid_sample(vel,grid,padding_mode='border',align_corners=True).permute(0,2,3,1)
        grid=grid-step
        alive=alive&(grid.abs().amax(-1)[:,None]<=1)
        queue.append((grid,alive))
        if len(queue)>=3:
            q=[]
            for j,(gr,mask) in enumerate(queue):
                q.append(F.grid_sample(z[:,:,-1-j],gr,padding_mode='zeros',align_corners=True)*mask)
            out.append(torch.stack(q).mean(0))
            coverage.append(queue[0][1].float().mean((1,2,3)))
            queue.pop(0)
    return torch.stack(out,2),torch.stack(coverage,1),gain


def feat(kind,mu,initial,b,traceblock):
    bm=b.mean(2,keepdim=True)
    im=initial.mean(2,keepdim=True)
    a=traceblock
    if kind=='trshuffle':
        # Fixed nonmonotone reordering, identical multiset of fields within a release.
        perm=torch.randperm(b.size(2),generator=torch.Generator().manual_seed(199)).to(b.device)
        a=a.index_select(2,perm)
    am=a.mean(2,keepdim=True)
    fs=[mu-bm,im-mu,b-bm,am,a-am]
    if kind=='trdc':
        fs=fs[:-1]
    return torch.stack([z.expand_as(b) for f in fs for z in (f,lowpass(f))],-1)


class Traced:
    def __init__(self,kind,stride,seed):
        self.kind=kind
        self.lib=Templates()
        self.weights=torch.load(ROOT/'models'/f'{kind}_s{stride}_seed{seed}_r1.pt',map_location='cuda')

    def __call__(self,init,h,b,t):
        if t==0:
            self.mu=self.lib.context(init)[3]
            self.path=trace(init,400)[0]
        if t+b.size(2)>self.path.size(2):
            self.path=trace(init,t+b.size(2))[0]
        f=feat(self.kind,self.mu,init,b,self.path[:,:,t:t+b.size(2)])
        return torch.einsum('bctyxk,ck->bctyx',f,self.weights[stage(t)])


def probe():
    rows=[]
    for split in ('train','development'):
        cs=cases(split,[200] if split=='train' else [400,40],200)
        for i in range(0,len(cs),6):
            batch=cs[i:i+6]
            init=fields(batch,0,20)
            p,cov,g=trace(init,200)
            y=fields(batch,20,200)
            for t in range(0,200,20):
                zz=p[:,:,t:t+20]
                yy=y[:,:,t:t+20]
                a=zz-zz.mean(2,keepdim=True)
                b=yy-yy.mean(2,keepdim=True)
                dot=(a*b).flatten(1).mean(1)
                power=lambda f:f.square().flatten(1).mean(1)
                for j,row in enumerate(batch):
                    rows.append(dict(split=split,file=row['file'],start=row['start'],first=t+1,gain=float(g[j]),
                        support=float(cov[j,t:t+20].mean()),corr=float((dot/(power(a)*power(b)).sqrt().clamp_min(1e-12))[j]),
                        mse_delta=float((power(a)-2*dot)[j]),pred_power=float(power(a)[j]),true_power=float(power(b)[j])))
    table(RESULTS/'transport_probe.csv',rows)


def fit(kinds,stride,seed):
    native=Native()
    lib=Templates()
    data=[]
    rows=cases('train',[20,240],200)
    for i in range(0,len(rows),6):
        batch=rows[i:i+6]
        init=fields(batch,0,20)
        data.append((init,fields(batch,20,200),lib.context(init,[r['group'] for r in batch])[3],trace(init,200)[0]))
    for kind in kinds:
        stats={}
        w=None
        for rnd in range(2):
            for i,(init,y,mu,path) in enumerate(data):
                buf=[]
                def act(init,h,b,t):
                    f=feat(kind,mu,init,b,path[:,:,t:t+stride])
                    buf.append(f)
                    return torch.zeros_like(b) if w is None else torch.einsum('bctyxk,ck->bctyx',f,w[stage(t)])
                for t,h,b,q in blocks(native,init,200,stride,act):
                    f=buf.pop()
                    g=torch.Generator(device=b.device).manual_seed(seed+100*i+t)
                    ix=torch.randperm(2048,device=b.device,generator=g)[:256]
                    z=f.flatten(3,4)[:,:,:,ix].permute(1,0,2,3,4).reshape(2,-1,f.size(-1)).double()
                    r=(y[:,:,t:t+stride]-b).flatten(3,4)[:,:,:,ix].transpose(0,1).reshape(2,-1,1).double()
                    s=stage(t)
                    gram,rhs=z.transpose(1,2)@z,z.transpose(1,2)@r
                    if s not in stats:
                        stats[s]=[gram,rhs]
                    else:
                        stats[s][0]+=gram
                        stats[s][1]+=rhs
            ws=[]
            for s in range(3):
                gram,rhs=stats[s]
                ridge=gram.diagonal(dim1=-1,dim2=-2).mean(-1)*.002
                ws.append(torch.linalg.solve(gram+ridge[:,None,None]*torch.eye(gram.size(-1),device=gram.device),rhs).squeeze(-1))
            w=torch.stack(ws).float()
            torch.save(w.cpu(),ROOT/'models'/f'{kind}_s{stride}_seed{seed}_r{rnd}.pt')
            print(kind,rnd,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--arms',nargs='+',default=['trordered','trshuffle','trdc'])
    a.add_argument('--probe',action='store_true')
    a.add_argument('--stride',type=int,default=20)
    a.add_argument('--seed',type=int,default=42)
    args=a.parse_args()
    with torch.no_grad():
        if args.probe:
            probe()
        fit(args.arms,args.stride,args.seed)
