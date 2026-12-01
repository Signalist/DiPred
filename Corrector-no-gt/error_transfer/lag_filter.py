"""Learn the signed time displacement of forecast fluctuations from autonomous histories."""
import argparse
import math
import time

import numpy as np
import torch
from torch import nn
from .data import Episodes, ROOT, groups
from .metrics import record, save
from .model import System
from wake_audit.evaluate import configure

OFFSETS = (1,4,8)
ARMS = ('signed','symmetric','invariant','point','independent','single')


def derivative_enabled(system,h):
    if system.domain != 'dipred' or not torch.is_grad_enabled() or not h.requires_grad:
        return system.base(h.contiguous())
    n = system.base
    return n.net.rollout.__wrapped__(n.net,(h.contiguous()-n.mean)/n.std,sign=0)*n.std+n.mean


class FieldPath:
    def __init__(self,domain,backbone=42,independent=False):
        self.system = System(domain,backbone)
        self.independent = independent
        self.flat = None
        if domain=='dipred' and not independent:
            from residual_evolution.position import Policy
            self.flat = Policy('flat',42)
            self.flat.net.requires_grad_(False)

    def centers(self,x,h,r,t):
        if self.independent:
            return r,r
        b = derivative_enabled(self.system,h)
        p = self.system.center(x,h,b,r,t)
        if self.flat is not None:
            p = b+self.flat(x,h,b,t,r[:,:,:1],p-b)
        return b,p


class Filter(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode = mode
        # Each coefficient multiplies a measured field or a difference, never a free field output.
        self.net = nn.Sequential(nn.Conv2d(30,16,3,padding=1),nn.Tanh(),nn.Conv2d(16,34,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('lead',torch.arange(20))

    def descriptors(self,x,h,b,r,p,t,scale):
        z = [a/scale for a in (x,h,b,r)]
        v = []
        for a in z:
            if self.mode=='invariant':
                a = a.sort(2).values
            av = a.mean(2)
            v.extend((av,(a-av.unsqueeze(2)).square().mean(2).clamp_min(1.e-12).sqrt(),
                      a[:,:,-5:].mean(2)-a[:,:,:5].mean(2)))
        uv = (p.mean(2)-r.mean(2))/scale.squeeze(2)
        unit = torch.ones_like(uv[:,:1])
        v += [uv,unit*math.exp(-t/80),unit*(1-math.exp(-t/240)),
              unit*scale.flatten().log().view(-1,1,1,1)/4,unit*(t==0)]
        return torch.cat(v,1)

    def shifts(self,a,k):
        lo = a.index_select(2,(self.lead-k).clamp_min(0))
        hi = a.index_select(2,(self.lead+k).clamp_max(19))
        return (hi-lo)*.5,(hi+lo)*.5-a

    def forward(self,x,h,b,r,p,t,action='normal'):
        scale = x.square().mean((1,2,3,4),keepdim=True).clamp_min(1.e-14).sqrt()
        weights = self.net(self.descriptors(x,h,b,r,p,t,scale)).tanh().reshape(len(x),2,17,1,32,64)
        xm,hm,bm,rm,pm = [a.mean(2,keepdim=True) for a in (x,h,b,r,p)]
        # Common instantaneous controls fit amplitude and level, also available in symmetric/point models.
        direct = (xm-pm,hm-pm,rm-pm,b-bm,r-rm)
        delta = sum(.5*weights[:,:,i]*u for i,u in enumerate(direct))
        bank = []
        for carrier in (b,r):
            for k in OFFSETS:
                odd,even = self.shifts(carrier,k)
                if self.mode=='symmetric':
                    _,odd = self.shifts(carrier,k+2)
                if self.mode=='invariant':
                    # Preserve the same temporal multiset at every pixel; erase the carrier's ordering.
                    odd,even = self.shifts(carrier.sort(2).values,k)
                if action=='reverse':
                    odd = -odd
                bank += [odd,even]
        if self.mode!='point':
            change = sum(weights[:,:,i+5]*u for i,u in enumerate(bank))
            delta = delta+(change-change.mean(2,keepdim=True))
        return p+delta


def run_block(field,head,x,h,r,t,action='normal'):
    b,p = field.centers(x,h,r,t)
    return head(x,h,b,r,p,t,action).contiguous()


def filepath(d,mode,seed,backbone):
    return ROOT/'weights'/f'lag_{d}_{mode}_{seed}_b{backbone}.pt'


class Source:
    def __init__(self,d,field,seed):
        data = Episodes(d,'fit')
        rows = data.cases(400,'fit',seed)
        self.groups = {}
        for i,r in enumerate(rows):
            self.groups.setdefault(r['re'],[]).append(i)
        self.rows = rows
        xs,refs,targets = [],[],[]
        with torch.no_grad():
            for batch in groups(rows,8):
                a = data.load(batch,400)
                x = a[:,:,:20].contiguous()
                exc = [r['group' if d=='dipred' else 'file'] for r in batch]
                refs.append(field.system.reference(x,400,exc).contiguous())
                xs.append(x)
                targets.append(a[:,:,20:].contiguous())
        self.x,self.ref,self.truth = map(torch.cat,(xs,refs,targets))
        self.cache = torch.empty((len(rows),20,2,20,32,64),device='cuda',dtype=torch.float32)

    @torch.no_grad()
    def refresh(self,field,head):
        for i in range(0,len(self.rows),8):
            x=self.x[i:i+8]; ref=self.ref[i:i+8]; h=x
            for j in range(20):
                self.cache[i:i+len(x),j].copy_(h)
                h=run_block(field,head,x,h,ref[:,:,20*j:20*j+20],20*j)

    def sample(self,rng,n):
        keys=sorted(self.groups)
        return [int(rng.choice(self.groups[keys[int(rng.integers(len(keys)))]])) for _ in range(n)]


def fit(d,mode,seed,backbone,steps):
    start=time.perf_counter()
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=Filter(mode).cuda()
    field=FieldPath(d,backbone,mode=='independent')
    fitdata=Source(d,field,seed)
    opt=torch.optim.Adam(model.parameters(),lr=.0015)
    metrics=[]
    for step in range(steps):
        if step%80==0:
            fitdata.refresh(field,model)
        ids=fitdata.sample(rng,5)
        # Equal draws from start, near-term, 161-200, and long source trajectories.
        ranges=((0,1),(1,6),(6,10),(10,18))
        lo,hi=ranges[step%4]
        j=int(rng.integers(lo,hi))
        x=fitdata.x[ids]
        h=fitdata.cache[ids,j]
        r=fitdata.ref[ids]
        truth=fitdata.truth[ids]
        norm=(x-x.mean(2,keepdim=True)).square().mean((1,2,3,4)).clamp_min(1.e-10)
        losses=[]
        for k in range(3):
            t=(j+k)*20
            h=run_block(field,model,x,h,r[:,:,t:t+20],t)
            losses.append(((h-truth[:,:,t:t+20]).square().mean((1,2,3,4))/norm).mean())
            if mode=='single':
                h=h.detach()
        loss=sum(losses)/len(losses)
        if not torch.isfinite(loss):raise ValueError((step,loss))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        opt.step()
        metrics.append(float(loss.detach()))
        if (step+1)%80==0 or step+1==steps:
            torch.cuda.synchronize()
            print('lag fit',d,mode,step+1,round(np.mean(metrics[-80:]),4),round(time.perf_counter()-start,1),flush=True)
    torch.save(dict(model=model.cpu().state_dict(),domain=d,mode=mode,seed=seed,backbone=backbone,
                    steps=steps,train_seconds=time.perf_counter()-start,train_origins=len(fitdata.rows),
                    loss=metrics),filepath(d,mode,seed,backbone))


@torch.inference_mode()
def score(d,arms,seed,backbone,role,H):
    ds=Episodes(d,role);cases=ds.cases(H,role,seed);out=[]
    for arm in arms:
        mode='signed' if arm=='reverse' else arm
        model=Filter(mode).cuda().eval()
        model.load_state_dict(torch.load(filepath(d,mode,seed,backbone),map_location='cuda')['model'])
        field=FieldPath(d,backbone,mode=='independent')
        for batch in groups(cases,6):
            a=ds.load(batch,H);x=a[:,:,:20].contiguous();h=x
            ref=field.system.reference(x,H)
            for t in range(0,H,20):
                h=run_block(field,model,x,h,ref[:,:,t:t+20],t,arm)
                record(out,d,seed,role,f'lag_b{backbone}_{arm}',batch,t,h,a[:,:,20+t:40+t])
        print('lag score',d,arm,flush=True)
    save(out,d,role,H,seed)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=('fit','score'))
    p.add_argument('domain',choices=('dipred','forced'))
    p.add_argument('--arms',nargs='+',default=['signed','symmetric','invariant'])
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--backbone',type=int,default=42)
    p.add_argument('--steps',type=int,default=320)
    p.add_argument('--role',choices=('dev','test'),default='dev')
    p.add_argument('--horizon',type=int,default=400)
    a=p.parse_args();configure('cuda')
    if a.task=='fit':
        for mode in a.arms:
            if mode not in ARMS:raise ValueError(mode)
            fit(a.domain,mode,a.seed,a.backbone,a.steps)
    else:score(a.domain,a.arms,a.seed,a.backbone,a.role,a.horizon)
