"""Train on own histories, then score each policy's complete autonomous trajectory."""
import argparse
import time
import torch
from .metrics import record,save
from .data import ROOT,Episodes,groups
from .model import System,Path,spectral_basis,regress,phase
from wake_audit.evaluate import configure

ARMS=['ordered','unordered','gap_unordered','no_shadow']
def path(d,a,seed):return ROOT/'weights'/f'{d}_{a}_{seed}.pt'


@torch.inference_mode()
def fit(d,seed,arms):
    start=time.perf_counter()
    data=Episodes(d,'fit');rows=data.cases(400,'fit',seed=seed)
    system=System(d);basis=spectral_basis(data,rows)
    for arm in arms:
        t0=time.perf_counter();weights=None
        for epoch in range(2):
            buf=[([],[]) for _ in range(4)]
            for batch in groups(rows,8):
                a=data.load(batch,400);x=a[:,:,:20].contiguous()
                exclude=[r['group' if d=='dipred' else 'file'] for r in batch]
                p=Path(system,x,400,basis,arm,weights,exclude)
                for t in range(0,400,20):
                    v,b,center,q=p.step(t)
                    y=a[:,:,t+20:t+40]
                    z=p.encode(y-center)
                    s=buf[phase(t)];s[0].append(q);s[1].append(z)
            weights=[regress(torch.cat(xs),torch.cat(ys)) for xs,ys in buf]
            dest=path(d,arm,seed)
            obj=dict(basis=basis.cpu(),weights=[{k:v.cpu() for k,v in m.items()} for m in weights],arm=arm,seed=seed,
                     epoch=epoch,domain=d,train_files=len(data.rows),train_origins=len(rows),train_seconds=time.perf_counter()-t0)
            torch.save(obj,dest if epoch else dest.with_suffix('.first.pt'))
        print('fit',d,arm,round(time.perf_counter()-t0,1),flush=True)
    print('total',d,round(time.perf_counter()-start,1),flush=True)


@torch.inference_mode()
def score(d,seed,role,H,arms):
    data=Episodes(d,role);rows=data.cases(H,role)
    sys=System(d);out=[]
    for name in arms:
        base=name in ('native','strong','mean','open','reference')
        if not base:
            key='ordered' if name=='reverse' else name
            dest=path(d,key,seed)
            if key.endswith('_first'):
                dest=path(d,key[:-6],seed).with_suffix('.first.pt')
            state=torch.load(dest,map_location='cuda')
        for batch in groups(rows,6):
            a=data.load(batch,H);x=a[:,:,:20].contiguous();h=x
            special=None
            if name in ('open','reference'):
                if d!='forced':raise ValueError((name,d))
                special=sys.suite.run(name,x,H)[0]
            elif name=='strong':
                ref=sys.reference(x,H)
            elif not base:
                policy=Path(sys,x,H,state['basis'],name.replace('_first',''),state['weights'])
            for t in range(0,H,20):
                if special is not None:v=special[:,:,t:t+20]
                elif name=='mean':v=x.mean(2,keepdim=True).expand(-1,-1,20,-1,-1)
                elif name=='native':v=sys.base(h)
                elif name=='strong':v=sys.center(x,h,sys.base(h),ref[:,:,t:t+20],t)
                else:v=policy.step(t)[0]
                h=v.contiguous()
                record(out,d,seed,role,name,batch,t,v,a[:,:,20+t:40+t])
        print('score',d,name,flush=True)
    save(out,d,role,H,seed)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=('fit','score'));p.add_argument('domain',choices=('dipred','forced'))
    p.add_argument('--arms',nargs='+',default=ARMS);p.add_argument('--role',choices=('dev','test'),default='dev')
    p.add_argument('--horizon',type=int,default=400);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    configure('cuda')
    if a.task=='fit':fit(a.domain,a.seed,a.arms)
    else:score(a.domain,a.seed,a.role,a.horizon,a.arms)
