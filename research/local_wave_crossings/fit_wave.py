import argparse
import time
import numpy as np
import pandas as pd
import torch
from fit_state import load_split,device,probability
from records import records
from wave_model import ROOT,Wave,UNIT,ARMS

def data(role,task):
    raw=load_split(role)
    x=raw['x'].cuda()
    rows=raw['rows']
    if task=='prefix':
        return (x[:,:,:8],),x[:,:,8:20],rows
    parent=records(role)
    assert rows==parent['rows'] and torch.equal(raw['y'],parent['truth'])
    return (x,raw['b'].cuda(),parent['direct'].cuda()),raw['y'].cuda(),rows

def fit(task,arm,seed,steps,tr,va):
    x,y,rows=tr
    vx,vy,vrows=va
    torch.manual_seed(seed)
    net=Wave(task,arm).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    order=np.random.default_rng(seed).choice(len(y),(steps,8),p=probability(rows))
    vw=torch.tensor(probability(vrows),device='cuda',dtype=torch.float32)
    logs=[]
    best=float('inf')
    start=time.monotonic()
    for j in range(steps+1):
        row=dict(step=j)
        if j%75==0 or j==steps:
            with torch.no_grad():
                pred=torch.cat([net(*(v[i:i+8] for v in vx)) for i in range(0,len(vy),8)])
                curve=vw@((pred-vy).square().mean((1,3,4)))
                row.update(val=curve.mean().item(),val_first=curve[0].item(),val_late=curve[-4:].mean().item())
                if j==0:
                    base=vx[-1] if task=='future' else vx[0][:,:,-1:]
                    assert torch.equal(pred,base.expand_as(pred))
                if row['val']<best:
                    best=row['val']
                    torch.save(dict(state=net.state_dict(),step=j,task=task,arm=arm,seed=seed),ROOT/f'{task}_{arm}_{seed}.pt')
        if j<steps:
            ids=order[j]
            opt.zero_grad(set_to_none=True)
            pred=net(*(v[ids] for v in x))
            loss=((pred-y[ids])/UNIT).square().mean()
            loss.backward()
            row.update(train=loss.item()*UNIT**2,grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),2)),
                       motion_grad=net.velocity.weight.grad.norm().item())
            opt.step()
        logs.append(row)
    pd.DataFrame(logs).to_csv(ROOT/f'{task}_{arm}_{seed}_train.csv.gz',index=False)
    print(task,arm,seed,best,round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['prefix','future'])
    p.add_argument('--arms',nargs='+',default=ARMS,choices=ARMS)
    p.add_argument('--seeds',nargs='+',type=int,default=[42,7,109])
    p.add_argument('--steps',type=int,default=900)
    a=p.parse_args()
    device()
    torch.backends.cudnn.allow_tf32=True
    train,valid=[data(role,a.task) for role in ('fit','source_selection')]
    for seed in a.seeds:
        for arm in a.arms:
            fit(a.task,arm,seed,a.steps,train,valid)
