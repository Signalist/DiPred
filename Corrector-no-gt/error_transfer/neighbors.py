"""Local analog regression on signed errors of the backbone on source rollout histories."""
from pathlib import Path
import time
import torch
from .data import ROOT, Episodes, groups
from .model import System,phase,spectral_basis


def balanced_weights(query, refs, neighbors):
    # Locally linear reconstruction. Intersecting the small affine solution with a
    # bounded extrapolation radius prevents nearly duplicate histories from dominating.
    delta=refs[neighbors]-query[:,None]
    gram=delta@delta.transpose(1,2)
    radius=gram.diagonal(dim1=1,dim2=2).mean(1,keepdim=True).clamp_min(1.e-5)
    gram.diagonal(dim1=1,dim2=2).add_(.15*radius)
    a=torch.linalg.solve(gram,torch.ones_like(gram[:,:,:1]))[:,:,0]
    a=a/a.sum(1,keepdim=True).clamp_min(1e-9)
    u=torch.full_like(a,1/a.shape[1])
    return u+(a-u)/(a-u).abs().sum(1,keepdim=True).clamp_min(1.5)*1.5


def summaries(a,ordered):
    if not ordered:a=a.sort(1).values
    n=a.size(1);q=n//4
    return torch.cat((a.mean(1),a[:,-q:].mean(1)-a[:,:q].mean(1),
                      (a[:,:q].mean(1)+a[:,-q:].mean(1))/2-a[:,q:-q].mean(1)),1)


class Memory:
    def __init__(self,state,mode='local'):
        self.u=state['basis'].cuda();self.mode=mode
        self.stages=[{k:v.cuda() for k,v in g.items()} for g in state['stages']]
        self.ordered=mode!='invariant';self.calls=0

    def encode(self,a,s):
        return (a.transpose(1,2).flatten(2)@self.u)/(64*s[:,None,None])

    def decode(self,a,s):
        return ((a@self.u.T)*(64*s[:,None,None])).reshape(len(a),-1,2,32,64).transpose(1,2)

    def query(self,q,j,exclude=None):
        g=self.stages[j];z=(q-g['mu'])/g['sd']
        dist=torch.cdist(z,g['z'])
        if exclude is not None:
            dist=dist.masked_fill(exclude[:,None]==g['group'][None],float('inf'))
        ix=dist.topk(24,largest=False).indices
        weights=balanced_weights(z,g['z'],ix)
        err=(g['error'][ix].float()*weights[:,:,None,None]).sum(1)
        avg=err.mean(1,keepdim=True);fluct=err-avg
        if self.mode=='level':fluct=torch.zeros_like(fluct)
        if self.mode=='reverse':fluct=fluct.flip(1)
        if self.mode=='ac':avg=torch.zeros_like(avg)
        return g['alpha'][0]*avg+g['alpha'][1]*fluct

    def descriptors(self,x,h,b,r,s,t):
        # Normalized absolute geometry and stage-dependent autonomous history. No source labels.
        z0=self.encode(x,s);zh=self.encode(h,s);zb=self.encode(b,s);zr=self.encode(r,s)
        return torch.cat((s.log()[:,None],summaries(z0,self.ordered),summaries(zh,self.ordered),
                          summaries(zb,self.ordered),summaries(zr,self.ordered)),1)


def path(d,arm,seed):
    return ROOT/'weights'/f'local_{d}_{arm}_{seed}.pt'


def origins(data,H,seed):
    import numpy as np
    rows=[]
    for r in data.rows:
        length=data.arrays[r['file']].shape[1];end=length-20-H
        count=32 if data.domain=='forced' else 12
        rng=np.random.default_rng(seed+sum(map(ord,r['file'])))
        edges=np.linspace(0,end+1,count+1,dtype=int)
        for a,b in zip(edges,edges[1:]):
            if b>a:rows.append(dict(r,start=int(rng.integers(a,b))))
    return rows


def conditioned(q,e,group):
    q=q.cuda();e=e.cuda();group=group.cuda()
    mu=q.mean(0);sd=q.std(0,unbiased=False).clamp_min(.0005)
    # One speed measurement gets the weight of several modal coordinates.
    sd[0]=sd[0]/2
    z=((q-mu)/sd).contiguous()
    return dict(mu=mu,sd=sd,z=z,group=group,error=e.half(),alpha=torch.ones(2,device=z.device))


@torch.inference_mode()
def train(d,mode,seed):
    start=time.perf_counter();data=Episodes(d,'fit');samples=origins(data,400,seed)
    sys=System(d);u=spectral_basis(data,data.cases(400,'fit',seed))
    state=dict(basis=u.cpu(),stages=[])
    for epoch in range(2):
        mem=Memory(state,mode);buf=[[[],[],[]] for _ in range(4)]
        for batch in groups(samples,16):
            a=data.load(batch,400);x=a[:,:,:20].contiguous()
            excl=[r['group' if d=='dipred' else 'file'] for r in batch]
            gid=torch.tensor([round(r['re']) for r in batch],device=x.device)
            ref=sys.reference(x,400,excl);s=x.square().mean((1,2,3,4)).sqrt().clamp_min(1e-7);h=x
            for t in range(0,400,20):
                j=phase(t);b=sys.base(h);r=ref[:,:,t:t+20];center=sys.center(x,h,b,r,t)
                q=mem.descriptors(x,h,b,r,s,t);err=mem.encode(a[:,:,20+t:40+t]-center,s)
                for bucket,v in zip(buf[j],(q,err,gid)):bucket.append(v.cpu())
                h=(center+mem.decode(mem.query(q,j,gid),s) if epoch else center).contiguous()
        stages=[]
        for items in buf:
            g=conditioned(*(torch.cat(items[k]) for k in range(3)))
            # Leave the entire Reynolds group out when fitting the two calibration coefficients.
            z=g['z'];group=g['group'];e=g['error'].float();pred=[]
            for start_id in range(0,len(z),96):
                zz=z[start_id:start_id+96];grp=group[start_id:start_id+96]
                ds=torch.cdist(zz,z).masked_fill(grp[:,None]==group[None],float('inf'))
                ix=ds.topk(24,largest=False).indices;a=balanced_weights(zz,z,ix)
                pred.append((e[ix]*a[:,:,None,None]).sum(1))
            pred=torch.cat(pred);pm=pred.mean(1,keepdim=True);em=e.mean(1,keepdim=True)
            ratios=[(v*w).sum()/(v.square().sum().clamp_min(1.e-10)) for v,w in ((pm,em),(pred-pm,e-em))]
            g['alpha']=torch.stack(ratios).clamp(0,1)
            stages.append({k:v.cpu() for k,v in g.items()})
        state=dict(basis=u.cpu(),stages=stages,seed=seed,domain=d,mode=mode,epoch=epoch,
                   origins=len(samples),seconds=time.perf_counter()-start)
        dest=path(d,mode,seed);torch.save(state,dest if epoch else dest.with_suffix('.first.pt'))
        print(d,mode,epoch,'seconds',round(state['seconds'],1),'alpha',[g['alpha'].tolist() for g in stages],flush=True)


@torch.inference_mode()
def score(d,seed,role,H,arms):
    from .metrics import record,save
    data=Episodes(d,role);samples=data.cases(H,role,seed);sys=System(d);out=[]
    for arm in arms:
        mode='invariant' if arm=='invariant' else 'local'
        dest=path(d,mode,seed)
        if arm=='first':dest=dest.with_suffix('.first.pt')
        mem=Memory(torch.load(dest,map_location='cpu'),arm)
        for batch in groups(samples,8):
            a=data.load(batch,H);x=a[:,:,:20].contiguous();h=x
            s=x.square().mean((1,2,3,4)).sqrt().clamp_min(1e-7);ref=sys.reference(x,H)
            for t in range(0,H,20):
                b=sys.base(h);r=ref[:,:,t:t+20];center=sys.center(x,h,b,r,t)
                q=mem.descriptors(x,h,b,r,s,t);err=mem.query(q,phase(t))
                h=(center+mem.decode(err,s)).contiguous()
                record(out,d,seed,role,'knn_'+arm,batch,t,h,a[:,:,20+t:40+t])
        print('score',d,arm,flush=True)
    save(out,d,role,H,seed)


if __name__=='__main__':
    import argparse
    from wake_audit.evaluate import configure
    p=argparse.ArgumentParser();p.add_argument('task');p.add_argument('domain');p.add_argument('--seed',type=int,default=42)
    p.add_argument('--role',default='dev');p.add_argument('--horizon',type=int,default=400);p.add_argument('--arms',nargs='+',default=['local','invariant'])
    a=p.parse_args();configure('cuda')
    if a.task=='fit':
        for mode in a.arms:train(a.domain,mode,a.seed)
    else:score(a.domain,a.seed,a.role,a.horizon,a.arms)
