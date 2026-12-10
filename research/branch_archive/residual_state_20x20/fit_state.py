import argparse
import csv
import json
import math
import time

import numpy as np
import torch
from torch import nn

from state_data import CACHE, HERE, OUT, UNIT, dump, file_hash, pack, unpack
from spatial_state import network

WEIGHTS = HERE/'weights'
BATCH = 12
def device():
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

def load_split(role):
    path=CACHE/(role+'.pt')
    expected=json.loads((OUT/'cache.json').read_text())['splits'][role]['cache']
    if file_hash(path)!=expected:
        raise ValueError('Cache checksum mismatch: '+role)
    return torch.load(path,map_location='cpu')

def normalize(data,stats):
    return (data['f'].cuda()-stats['mean'])/stats['scale']

def tensors(data,stats):
    x=normalize(data,stats)
    y=pack((data['y'].cuda()-data['b'].cuda())/UNIT)
    assert torch.allclose(unpack(y)*UNIT+data['b'].cuda(), data['y'].cuda(),atol=1.e-7)
    return x,y

def probability(rows):
    names=[r['file'] for r in rows]
    p=np.array([1/names.count(s) for s in names])
    return p/p.sum()

def path(arm,seed,kind='best'):
    return WEIGHTS/f'{arm}_{seed}_{kind}.pt'

def restored(arm,seed,kind='best'):
    ck=torch.load(path(arm,seed,kind),map_location='cuda')
    m=network(arm).cuda()
    m.load_state_dict(ck['model'])
    return m.eval().requires_grad_(False)

@torch.no_grad()
def project(model,x):
    return torch.cat([model(a)[0] for a in x.split(BATCH)])

@torch.no_grad()
def score(model,x,y,p):
    e=project(model,x)-y
    leads=e.square().mean((2,3,4))
    leads=torch.as_tensor(p,device=x.device,dtype=x.dtype) @ leads
    return [a.item() for a in (leads.mean(),leads[0],leads[:5].mean(),leads[-5:].mean())]

def gradient(params):
    values=[p.grad.detach().square().sum() for p in params if p.grad is not None]
    return torch.stack(values).sum().sqrt() if values else torch.tensor(0.,device='cuda')

def fit(arm,seed,train,valid,p,pv,steps,small=False,folder=HERE):
    x,y=train
    xv,yv=valid
    torch.manual_seed(seed)
    model=network(arm).cuda()
    if small:
        x,y=x[:2],y[:2]
        p=np.ones(2)/2
    idx=np.random.default_rng(seed).choice(len(x),(steps,BATCH),p=p)
    idx=torch.tensor(idx,device='cuda')
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0001)
    key='tiny_'+arm if small else arm
    vals=[]
    header=['step','loss','first','early','late','delta_power','state_var','grad','encoder_grad','state_update_grad','lr']
    logs=folder/'results'
    weights=folder/'weights'
    logs.mkdir(parents=True,exist_ok=True)
    weights.mkdir(parents=True,exist_ok=True)
    log=logs/f'train_{key}_{seed}.csv'
    zero=model(x[:2])[0].detach().abs().max().item()
    assert zero==0.
    best=float('inf')
    start=time.monotonic()
    with log.open('w',newline='') as file:
        writer=csv.writer(file,lineterminator="\n")
        writer.writerow(header)
        for j in range(steps+1):
            if j==0 or j%100==0 or j==steps:
                val=score(model,xv,yv,pv)
                vals.append(dict(step=j,mse=val[0]*UNIT**2,first=val[1]*UNIT**2,early=val[2]*UNIT**2,late=val[3]*UNIT**2))
                if val[0]<best and not small:
                    best=val[0]
                    torch.save(dict(arm=arm,seed=seed,step=j,model=model.state_dict()),weights/path(arm,seed).name)
                dump(logs/f'val_{key}_{seed}.json',vals)
                if j in (0,400,800,steps):
                    print(key,seed,j,vals[-1]['mse'],round(time.monotonic()-start,1),flush=True)
                if j==steps:
                    break
            # Fixed common schedule, with matched observations at 400 and 800.
            rate=.0015 if j<400 else .00065 if j<800 else .00025
            for g in opt.param_groups:
                g['lr']=rate
            batch=idx[j]
            opt.zero_grad(set_to_none=True)
            d,z,_=model(x[batch])
            e=(d-y[batch]).square().mean((0,2,3,4))
            loss=e.mean()
            loss.backward()
            grad=nn.utils.clip_grad_norm_(model.parameters(),2.)
            enc=gradient(model.encoder.parameters())
            branch=gradient(model.transition.parameters()) if hasattr(model,'transition') else enc
            metrics=torch.stack((loss,e[0],e[:5].mean(),e[-5:].mean(),d.square().mean(),z.var(),grad,enc,branch)).detach().cpu().tolist()
            writer.writerow([j+1,*metrics,rate])
            if j in (0,1,2,9) or j%50==0:
                file.flush()
            if j==2:
                assert enc.item()>0 and branch.item()>0 and math.isfinite(grad.item())
            opt.step()
    if not small:
        torch.save(dict(arm=arm,seed=seed,step=steps,model=model.state_dict()),weights/path(arm,seed,'last').name)

def main(args):
    device()
    OUT.mkdir(exist_ok=True)
    WEIGHTS.mkdir(exist_ok=True)
    tr,va=(load_split(k) for k in ('fit','source_selection'))
    stats_path=WEIGHTS/'normalization.pt'
    if not stats_path.exists():
        f=tr['f'].cuda()
        std,mean=torch.std_mean(f,dim=(0,1,2,3),unbiased=False)
        torch.save(dict(mean=mean.cpu(),scale=std.clamp_min(.001).cpu()),stats_path)
        del f
    stats=torch.load(stats_path,map_location='cuda')
    x,y=tensors(tr,stats)
    xv,yv=tensors(va,stats)
    p,pv=probability(tr['rows']),probability(va['rows'])
    del tr,va
    if args.arms[0] not in ('direct','direct_long','simple_fit'):
        base=restored(args.base,42)
        y=y-project(base,x)
        yv=yv-project(base,xv)
    if args.tiny:
        fit(args.arms[0],args.seeds[0],(x,y),(xv,yv),p,pv,100,small=True)
    for seed in args.seeds:
        for arm in args.arms:
            fit(arm,seed,(x,y),(xv,yv),p,pv,args.steps,folder=HERE/args.output_dir)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--arms',nargs='+',required=True)
    parser.add_argument('--seeds',nargs='+',type=int,default=[42])
    parser.add_argument('--steps',type=int,default=1200)
    parser.add_argument('--tiny',action='store_true')
    parser.add_argument('--base',default='direct')
    parser.add_argument('--output-dir',default='.')
    main(parser.parse_args())

