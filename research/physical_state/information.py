"""Factorial masking and file-count learning curves. The actual native anchor is identical for all heads."""
import json
import numpy as np
import pandas as pd
import torch
from .data import Bases,OUT,ROLES,read_cases,common_tape,common_windows
from .model import Moments,UNIT

ARMS=('R','RH','RB','RHB')


def columns(arm,h,r,b):
    past=h if 'H' in arm else r
    future=b if 'B' in arm else r
    # Masked input slots receive different summaries of the available residual.
    a=[r.mean(2,keepdim=True),r[:,:,-1:],r[:,:,-5:],r]
    a[2]=a[2].mean(2,keepdim=True)
    a += [past[:,:,-1:]-past.mean(2,keepdim=True),
          past.mean(2,keepdim=True)-past.mean((2,3,4),keepdim=True),
          future-future.mean(2,keepdim=True),
          future.mean(2,keepdim=True)-future.mean((2,3,4),keepdim=True)]
    return torch.stack([(v.expand_as(b)/UNIT).tanh() for v in a],-1)


def train(uv,pair,rows,proto):
    bygroup={}
    for i,r in enumerate(rows):
        bygroup.setdefault(r['group'],[]).append(i)
    rng=np.random.default_rng(42)
    group_order=rng.permutation(sorted(bygroup))
    bags=[rng.permutation(bygroup[k]) for k in group_order]
    order=[bag[t] for t in range(max(map(len,bags))) for bag in bags if t<len(bag)]
    w={}
    for n in (5,15,len(uv)):
        take=order[:n]
        for arm in ARMS:
            stats=[[Moments() for g in range(4)] for c in range(2)]
            for i,j,h,r,b,p,y in common_windows(uv[take],pair[take],proto):
                z=columns(arm,h,r,b)[:,:,:,::2,::2]
                e=(y-b)[:,:,:,::2,::2]
                for c in range(2):
                    for g,sl in enumerate((slice(0,5),slice(5,10),slice(10,15),slice(15,20))):
                        stats[c][g].add(z[:,c,sl].reshape(-1,8),e[:,c,sl].reshape(-1,1))
            w[n,arm]=torch.stack([torch.stack([s.solve()[:,0] for s in row]) for row in stats])
    save=dict(weights={f'{n}/{a}':v.tolist() for (n,a),v in w.items()},file_order=[rows[i]['file'] for i in order])
    (OUT/f'information-{proto}.json').write_text(json.dumps(save)+'\n')
    return w


def main():
    base=Bases()
    train_uv,rows=read_cases('fit')
    for proto in ('A','B'):
        w=train(train_uv,common_tape(base,'fit',proto,train_uv,rows),rows,proto)
        for role in ROLES:
            uv,rr=read_cases(role)
            tape=common_tape(base,role,proto,uv,rr)
            results=[]
            for i,j,h,r,b,p,y in common_windows(uv,tape,proto):
                for arm in ARMS:
                    z=columns(arm,h,r,b).unflatten(2,(4,5))
                    for n in (5,15,41):
                        delta=(z*w[n,arm][None,:,:,None,None,None,:]).sum(-1).flatten(2,3)
                        e=(b+delta-y).double()
                        val=torch.stack([e.square().mean((1,2,3,4)),(e-e.mean(2,keepdim=True)).square().mean((1,2,3,4))],-1).tolist()
                        for k,(mse,dyn) in enumerate(val):
                            row=rr[i+k]
                            results.append(dict(file=row['file'],start=row['start'],block=j+1,re=row['re'],
                                                arm=arm,n=n,mse=mse,dynamic=dyn))
            pd.DataFrame(results).to_csv(OUT/f'information-{role}-{proto}.csv.gz',index=False)
            print('information',proto,role,flush=True)

if __name__=='__main__':
    main()
