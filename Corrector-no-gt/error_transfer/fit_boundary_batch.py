"""Batch independent DiPred histories for the matched boundary response fits on one GPU."""
import argparse
import time
import torch
from .data import Episodes,groups
from .boundary_path import BoundaryPath,file
from .model import phase
from wake_audit.evaluate import configure


@torch.inference_mode()
def fit(arms,seed):
    start=time.perf_counter()
    ds=Episodes('dipred','fit');rows=ds.cases(400,'fit',seed)
    models=[BoundaryPath('dipred',arm,42,seed) for arm in arms]
    sizes=[1 if arm.startswith('isotropic') else (4 if arm in ('reliability','magnitude') else 2) for arm in arms]
    ws=[torch.zeros(4,k,device='cuda') for k in sizes]
    ss=[torch.zeros(4,k,k,device='cuda',dtype=torch.float64) for k in sizes]
    ys=[torch.zeros(4,k,device='cuda',dtype=torch.float64) for k in sizes]
    native=models[0].model
    for ep in range(3):
        for batch in groups(rows,5):
            a=ds.load(batch,400);x=a[:,:,:20].contiguous();b0=native.base(x)
            groups_out=[r['group'] for r in batch];reg=torch.tensor([r['re'] for r in batch],device='cuda')
            ref=native.reference(x,400,groups_out)
            for model in models:model.initialize(x,400,groups_out,reg,ref,b0)
            for t in range(0,400,20):
                b=[b0]*len(models) if t==0 else native.base(torch.cat([m.h for m in models]).contiguous()).split(len(batch))
                for i,m in enumerate(models):
                    _,pc,f=m.step(t,ws[i],b=b[i])
                    if t:
                        e=(m.memory.encode(a[:,:,20+t:40+t],m.s)-pc).double().flatten()
                        f=f.double().reshape(-1,sizes[i])
                        ss[i][phase(t)]+=f.T@f;ys[i][phase(t)]+=f.T@e
        for i,k in enumerate(sizes):
            diag=ss[i].diagonal(dim1=1,dim2=2);pen=.08*diag+.01*diag.mean(1,keepdim=True)+1.e-8
            ws[i]=torch.linalg.solve(ss[i]+torch.diag_embed(pen),ys[i].unsqueeze(-1)).squeeze(-1).float().clamp(-1.5,1.5)
            torch.save(dict(w=ws[i].cpu(),epoch=ep,mode=arms[i],seed=seed,backbone=42,
                            batched_arms=arms,shared_seconds=time.perf_counter()-start),file('dipred',arms[i],seed,42))
        print('batched DiPred boundary',arms,ep,round(time.perf_counter()-start,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='+',default=['ordered','unordered','no_pulse','isotropic'])
    p.add_argument('--seed',type=int,default=42);a=p.parse_args();configure('cuda');fit(a.arms,a.seed)
