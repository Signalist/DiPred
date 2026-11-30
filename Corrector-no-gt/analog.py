"""Conditional continuation of measured training flows in velocity-normalized coordinates."""
import argparse
import torch
import torch.nn.functional as F

from correct import lowpass,stage
from flow import ROOT,Native,blocks,cases,fields,records,zero


def embed(v):
    return F.avg_pool2d(v,4,4).flatten(1)


TEMPLATES=ROOT/'models'/'flow_templates.pt'


def build_templates():
    tracks=records('train')
    means,speeds=[],[]
    for r in tracks:
        seq=fields([dict(r,start=20)],0,440).permute(0,2,1,3,4).contiguous()
        means.append(seq.mean(1).cpu())
        speeds.append(seq.square().sum(2).mean((1,2,3)).sqrt().cpu())
    torch.save(dict(means=torch.cat(means),speed=torch.cat(speeds),groups=[r['group'] for r in tracks],
                    files=[r['file'] for r in tracks]),TEMPLATES)


class Templates:
    def __init__(self):
        state=torch.load(TEMPLATES,map_location='cuda')
        self.groups=state['groups']
        self.means,self.speed=state['means'],state['speed']
        self.shapes=embed(self.means/self.speed[:,None,None,None])

    def context(self,initial,exclude=None):
        mu=initial.mean(2)
        speed=initial.square().sum(1).mean((1,2,3)).sqrt()
        dist=(embed(mu/speed[:,None,None,None])[:,None]-self.shapes).square().mean(-1)
        if exclude is not None:
            banned=torch.tensor([[s==g for g in self.groups] for s in exclude],device=dist.device)
            dist=dist.masked_fill(banned,float('inf'))
        val,idx=dist.topk(3,largest=False)
        alpha=val.clamp_min(1e-10).reciprocal()
        alpha=alpha/alpha.sum(1,keepdim=True)
        ratio=speed[:,None]/self.speed[idx]
        mu=(alpha[:,:,None,None,None]*ratio[:,:,None,None,None]*self.means[idx]).sum(1).unsqueeze(2)
        return idx,alpha,ratio,mu,speed


class Library(Templates):
    def __init__(self):
        super().__init__()
        seq=torch.cat([fields([dict(r,start=20)],0,440) for r in records('train')])
        self.raw=seq.permute(0,2,1,3,4).contiguous()
        unit=self.means/self.speed[:,None,None,None]
        self.encoded=embed((self.raw/self.speed[:,None,None,None,None]-unit[:,None]).flatten(0,1)).reshape(len(seq),440,-1)

    def segment(self,ctx,history,stride,reverse=False):
        idx,alpha,ratio,mu,speed=ctx
        lag=torch.tensor([-19,-12,-6,0],device=history.device)
        frame=history[:,:,19+lag]-mu
        query=embed((frame/speed[:,None,None,None,None]).transpose(1,2).flatten(0,1)).reshape(len(history),4,-1)
        # Evaluate delays at matching convective time in each candidate donor.
        now=torch.arange(0,440,2,device=history.device)[None,None,:,None]
        sample=now+ratio[:,:,None,None]*lag
        valid=(sample[...,0]>=0)&((now[...,0]+ratio[:,:,None]*stride)<439)
        # Squared distances from every donor frame to each of four query snapshots.
        energy=self.encoded.square().mean(2)[idx]
        dot=self.encoded[idx]@query.transpose(1,2)[:,None]/query.size(-1)
        dist=energy[:,:,:,None]-2*dot
        delay=sample.round().long().clamp(0,439)
        loss=dist.gather(2,delay).mean(-1).masked_fill(~valid,float('inf'))
        best=now.flatten()[loss.argmin(2)]
        times=best[:,:,None]+ratio[:,:,None]*torch.arange(1,stride+1,device=history.device)
        lo=times.floor().long().clamp(0,438)
        w=(times-lo)[...,None,None,None]
        paths=torch.lerp(self.raw[idx[:,:,None],lo],self.raw[idx[:,:,None],lo+1],w)
        a=(paths*(alpha*ratio)[:,:,None,None,None,None]).sum(1).transpose(1,2)
        return a.flip(2) if reverse else a


def features(kind,ctx,initial,history,b,lib):
    mu=ctx[3]
    bm=b.mean(2,keepdim=True)
    im=initial.mean(2,keepdim=True)
    if kind=='analogmiddle':
        bm=b[:,:,b.size(2)//2:b.size(2)//2+1]
    if kind=='analogdiagonal':
        bm=b
    fs=[mu-bm,im-mu]
    if kind in ('analogsplit','analogmiddle'):
        fs.append(b-bm)
    elif kind not in ('analogmean','analogdiagonal'):
        a=lib.segment(ctx,history,b.size(2),reverse=kind=='analogreverse')
        am=a.mean(2,keepdim=True)
        if kind=='analogsegmentmean':
            fs.extend([am-mu,b-bm])
        else:
            fs.extend([am-mu,a-am,b-bm])
    return torch.stack([z.expand_as(b) for f in fs for z in (f,lowpass(f))],-1)


class Analog:
    def __init__(self,kind,stride,seed,library=None):
        self.kind=kind
        self.lib=(Library() if kind in ('analogphase','analogreverse','analogsegmentmean') else Templates()) if library is None else library
        self.w=None if kind=='analogstatic' else torch.load(ROOT/'models'/f'{kind}_s{stride}_seed{seed}_r1.pt',map_location='cuda')

    def __call__(self,init,h,b,t):
        if t==0:
            self.ctx=self.lib.context(init)
        if self.kind=='analogstatic':
            return self.ctx[3]-b
        f=features(self.kind,self.ctx,init,h,b,self.lib)
        return torch.einsum('bctyxk,ck->bctyx',f,self.w[stage(t)])


def fit(kinds,stride,seed):
    native=Native()
    lib=Library() if any(k in ('analogphase','analogreverse','analogsegmentmean') for k in kinds) else Templates()
    rows=cases('train',[20,240],200)
    data=[]
    for i in range(0,len(rows),6):
        group=rows[i:i+6]
        init=fields(group,0,20)
        data.append((init,fields(group,20,200),lib.context(init,[r['group'] for r in group])))
    for kind in kinds:
        stats={}
        weights=None
        for rnd in range(2):
            for i,(init,y,ctx) in enumerate(data):
                saved=[]
                def action(initial,h,b,t):
                    f=features(kind,ctx,initial,h,b,lib)
                    saved.append(f)
                    return zero(initial,h,b,t) if weights is None else torch.einsum('bctyxk,ck->bctyx',f,weights[stage(t)])
                for t,h,b,q in blocks(native,init,200,stride,action):
                    f=saved.pop()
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
            weights=torch.stack(ws).float()
            torch.save(weights.cpu(),ROOT/'models'/f'{kind}_s{stride}_seed{seed}_r{rnd}.pt')
            print(kind,stride,seed,rnd,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--build',action='store_true')
    a.add_argument('--arms',nargs='+',default=['analogmean','analogphase','analogreverse'])
    a.add_argument('--stride',type=int,default=20)
    a.add_argument('--seed',type=int,default=42)
    args=a.parse_args()
    with torch.no_grad():
        if args.build:
            build_templates()
        fit(args.arms,args.stride,args.seed)
