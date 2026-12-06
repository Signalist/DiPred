"""Train fixed-budget paired energy ranks or an unconstrained direct residual field on disjoint files."""
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from plaus_data import HERE,SOURCE,TRAIN,VAL,data,sample,batch,device,sha
from plaus_net import PathNet,matched_power


def negpaths(bank,c,y,wrong,rng,mode,step):
    n=len(c);ii=torch.arange(n,device=c.device)
    def actual():
        j=torch.as_tensor(rng.integers(0,10,n),device=c.device)
        draws=bank[ii,:,j.clamp_max(6)]
        return torch.where((j>6)[:,None,None,None,None],c,draws)
    raw=actual()
    if mode=='raw':
        return (raw,actual(),actual())
    return raw,matched_power(y,c),wrong if step%2==0 else y.roll(int(rng.choice([5,9,13])),2)


def rank_values(m,x,b,paths):
    ctx,mean,scale=m.context(x,b);n=len(paths)
    rep=lambda z:torch.cat([z]*n)
    return m.conditional(rep(ctx),rep(mean),rep(scale),rep(x),torch.cat(paths)).reshape(n,len(x))


def fit(ds,mode,seed,steps):
    rng=np.random.default_rng(seed);draw=np.random.default_rng(seed+863)
    torch.manual_seed(seed);m=PathNet(mode).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.001)
    indices={r:rng.choice(len(d['rows']),(steps,2),p=d['prob']) for r,d in ds.items()}
    logs=[];start=time.perf_counter()
    for step in range(steps):
        x,b,c,y,scale,wrong=sample(ds,step,indices)
        if mode=='direct':
            p=m(x,b,c);e=(p-y).square().mean((1,3,4))
            loss=(e.mean(1)/scale).mean()
            row=dict(mse=e.mean().item(),first=e[:,0].mean().item(),last5=e[:,-5:].mean().item())
        else:
            negatives=negpaths(b,c,y,wrong,draw,mode,step)
            logits=rank_values(m,x,b,[y,*negatives])
            gaps=logits[:1]-logits[1:]
            loss=F.softplus(-gaps).mean()
            row=dict(pair_acc=(gaps>0).float().mean().item(),actual_acc=(gaps[0]>0).float().mean().item(),
                     second_acc=(gaps[1]>0).float().mean().item(),third_acc=(gaps[2]>0).float().mean().item(),
                     gap=gaps.mean().item())
        opt.zero_grad(set_to_none=True);loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(m.parameters(),3)
        opt.param_groups[0]['lr']=.001 if step<steps*2/3 else .00025
        opt.step();row.update(step=step+1,objective=loss.item(),grad=gn.item(),seconds=time.perf_counter()-start)
        logs.append(row)
        if (step+1)%150==0:
            print(mode,step+1,round(float(np.mean([a['objective'] for a in logs[-150:]])),5),flush=True)
    tag=f'{mode}_{seed}_{steps}'
    pd.DataFrame(logs).to_csv(HERE/(tag+'_train.csv'),index=False)
    ck=dict(mode=mode,seed=seed,steps=steps,weights=m.state_dict())
    torch.save(ck,HERE/(tag+'.pt'))
    rid=dict(tag=tag,head_sha=sha(HERE/(tag+'.pt')),code_sha=sha(HERE/'plaus_net.py'),
             source_split_sha=sha(HERE/'source_split.json'),center_sha=sha(SOURCE/'expanded_affine_42_1200.pt'),
             samples=steps*6,steps=steps,params=sum(q.numel() for q in m.parameters()),wall_seconds=time.perf_counter()-start)
    (HERE/(tag+'_receipt.json')).write_text(json.dumps(rid,indent=2)+'\n')


def restore(mode,seed=42,steps=600):
    tag=f'{mode}_{seed}_{steps}';p=HERE/(tag+'.pt')
    assert sha(p)==json.loads((HERE/(tag+'_receipt.json')).read_text())['head_sha']
    a=torch.load(p,map_location='cpu');n=PathNet(mode).cuda().eval().requires_grad_(False)
    n.load_state_dict(a['weights']);return n


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--modes',nargs='+',choices=['mixed','raw','direct'],default=['mixed','raw','direct'])
    a.add_argument('--seed',type=int,default=42);a.add_argument('--steps',type=int,default=600)
    args=a.parse_args();device();ds=data()['direction']
    for mode in args.modes:fit(ds,mode,args.seed,args.steps)
