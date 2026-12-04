import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from fit_state import probability,device
from prepare import CACHE
from modes import ROOT as PARENT
from source_model import coefficients,speeds,transported
from state_data import file_hash,UNIT
from signed_model import ROOT,Estimator,features

def dataset(role, mode="joint"):
    path=CACHE/(role+'.pt')
    assert file_hash(path)==json.loads((PARENT/'verification.json').read_text())['intermediate_cache'][role]
    d=torch.load(path)
    xs,qs=[],[]
    for i in range(0,len(d['rows']),12):
        ix=slice(i,i+12)
        px,b,v,y=[d[k][ix].cuda() for k in ('pixel_features','native','direct','truth')]
        xs.append(features(px,b,b if mode=="raw" else v,mode))
        e=y-v
        qs.append(e-transported(e,speeds(px),coefficients()))
    return torch.cat(xs),(d['truth']-d['native' if mode=='raw' else 'direct']).cuda(),torch.cat(qs),probability(d['rows'])

def train(arm,seed,tr,va,steps):
    x,e,q,p=tr
    xv,ev,qv,pv=va
    y,yv=(q,qv) if arm in ('remainder','phase_q') else (e,ev)
    scale=sum(chunk.square().sum((0,1,3,4)) for chunk in x.split(16))
    scale=(scale/(len(x)*2*32*64)).sqrt().clamp_min(1e-5)[None,None,:,None,None]
    torch.manual_seed(seed)
    net=Estimator(arm).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    order=np.random.default_rng(seed).choice(len(x),(steps,10),p=p)
    best=np.inf
    logs=[]
    start=time.monotonic()
    for j in range(steps+1):
        row=dict(step=j)
        if j%50==0 or j==steps:
            with torch.no_grad():
                pred=torch.cat([net(part/scale) for part in xv.split(10)])
                loss=(pred-yv).square().mean((1,3,4)).cpu().numpy()
                curve=pv@loss
                row.update(val=curve.mean(),val_first=curve[0],val_late=curve[-5:].mean())
                if row['val']<best:
                    best=row['val']
                    torch.save(dict(model=net.state_dict(),scale=scale,step=j,arm=arm,seed=seed),ROOT/f'{arm}_{seed}.pt')
                if j==0:
                    assert pred.abs().max()==0
        if j<steps:
            ids=order[j]
            opt.zero_grad(set_to_none=True)
            d=net(x[ids]/scale)
            losses=((d-y[ids])/UNIT).square().mean((0,1,3,4))
            losses.mean().backward()
            grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            row.update(train=losses.mean().item()*UNIT**2,first=losses[0].item()*UNIT**2,
                       late=losses[-5:].mean().item()*UNIT**2,power=d.square().mean().item(),
                       grad=grad.item(),encoder_grad=net.shared.weight.grad.norm().item())
            opt.step()
        logs.append(row)
    pd.DataFrame(logs).to_csv(ROOT/f'{arm}_{seed}_training.csv.gz',index=False)
    print(arm,seed,steps,'best',best,'elapsed',round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arms',nargs='+')
    parser.add_argument('--seeds',type=int,nargs='+',default=[42])
    parser.add_argument('--steps',type=int,default=600)
    args=parser.parse_args()
    device()
    torch.backends.cudnn.allow_tf32=True
    def mode(arm):
        if arm.startswith('phase_'):
            return 'moving_phase'
        return arm if arm in ('raw','motion','fixed_phase','moving_phase','envelope') else 'joint'
    for schema in dict.fromkeys(map(mode,args.arms)):
        tr,va=[dataset(role,schema) for role in ('fit','source_selection')]
        for arm in args.arms:
            if mode(arm)==schema:
                for seed in args.seeds:
                    train(arm,seed,tr,va,args.steps)
        del tr,va
