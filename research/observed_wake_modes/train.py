"""Fit physically equivalent full-field MSE and score individual measured windows."""
import argparse
import copy
import numpy as np
import pandas as pd
import torch
from evaluate import metrics
from fit_state import probability, device
from state_data import UNIT
from modes import ROOT, Readout, physical
from prepare import CACHE, ROLES

SEEDS = (42, 7, 109)


def training_data(data, kind):
    features=data[kind+'_features'].cuda()
    error=(data['truth']-data['direct']).cuda()/UNIT
    if kind=='pixel':
        z=error.transpose(1,2).flatten(2).transpose(1,2)
        factor=1.
    else:
        z=data[kind+'_target'].cuda()
        factor=float(z.shape[1])
    physical_power=error.square().mean((1,2,3,4))
    floor=physical_power-factor*z.square().mean((1,2))
    assert floor.min()>-1e-4
    return features,z,floor,factor


def per_window(model,x,z,floor,factor,mode):
    out=model(x,mode)
    return floor+factor*(out-z).square().mean((1,2))


def fit(kind, mode, seed, train, valid, steps):
    torch.manual_seed(seed)
    arm=kind+'_'+mode
    train_x,target,floor,factor=training_data(train,kind)
    valid_x,v_target,v_floor,_=training_data(valid,kind)
    # One scale per stream, estimated from training only, preserving coefficient sign.
    scale=train_x.square().mean((0,1,3),keepdim=True).sqrt().clamp_min(.01)
    train_x=train_x/scale
    valid_x=valid_x/scale
    net=Readout().cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    weights=probability(train['rows'])
    v_weights=torch.as_tensor(probability(valid['rows']),device='cuda',dtype=torch.float32)
    batches=np.random.default_rng(seed).choice(len(weights),(steps,12),p=weights)
    best=float('inf')
    log=[]
    updates=[]
    for step in range(steps+1):
        if step%50==0 or step==steps:
            with torch.no_grad():
                scores=torch.cat([per_window(net,valid_x[i:i+4],v_target[i:i+4],v_floor[i:i+4],factor,mode)
                                  for i in range(0,len(v_weights),4)])
                mse=(scores@v_weights).item()*UNIT**2
                log.append(dict(step=step,mse=mse))
                if mse<best:
                    best=mse
                    checkpoint=dict(step=step,model=copy.deepcopy(net.state_dict()),scale=scale.clone(),arm=arm)
        if step==steps:
            break
        ids=batches[step]
        optimizer.zero_grad(set_to_none=True)
        loss=per_window(net,train_x[ids],target[ids],floor[ids],factor,mode).mean()
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2).item()
        updates.append(dict(step=step+1,mse=loss.item()*UNIT**2,grad_before_clip=grad))
        optimizer.step()
    torch.save(checkpoint,ROOT/f'{arm}_{seed}.pt')
    pd.DataFrame(log).to_csv(ROOT/f'{arm}_{seed}_validation.csv',index=False)
    pd.DataFrame(updates).to_csv(ROOT/f'{arm}_{seed}_training.csv.gz',index=False)
    print(arm,seed,'selected',checkpoint['step'],best,flush=True)
    return checkpoint


@torch.inference_mode()
def score(kind,mode,seed,checkpoint,include_bases):
    model=Readout().cuda().eval()
    model.load_state_dict(checkpoint['model'])
    windows,frames=[],[]
    for role in ROLES[1:]:
        data=torch.load(CACHE/(role+'.pt'))
        for i in range(0,len(data['rows']),6):
            sl=slice(i,i+6)
            base=data['direct'][sl].cuda()
            y=data['truth'][sl].cuda()
            x=data[kind+'_features'][sl].cuda()/checkpoint['scale']
            q=None if kind=='pixel' else data[kind+'_basis'][sl].cuda()
            code=model(x,mode)
            name=kind+'_'+mode
            candidates={name:base+physical(code,q)}
            if kind=='history' and mode=='full':
                candidates[name+'_reversed_sign']=base-physical(code,q)
                candidates[name+'_mean_only']=base+physical(code.mean(-1,keepdim=True).expand_as(code),q)
                candidates[name+'_wrong_time']=base+physical(code.flip(-1),q)
            if include_bases:
                candidates.update({a:data[a][sl].cuda() for a in ('native','simple','direct')})
            for arm,pred in candidates.items():
                m,l=metrics(pred,y,base)
                d=pred-base
                alignment=(2*(y-base)*d).mean((1,3,4))
                energy=d.square().mean((1,3,4))
                m.update(alignment=alignment.mean(1),spatial_x_mse=(pred.diff(dim=-1)-y.diff(dim=-1)).square().mean((1,2,3,4)))
                v=torch.stack(list(m.values()),1).cpu().numpy()
                times=torch.stack([l,alignment,energy],-1).cpu().numpy()
                for row,vals,ts in zip(data['rows'][sl],v,times):
                    keys=dict(split=role,**row,seed=seed,arm=arm)
                    windows.append(dict(**keys,**dict(zip(m,vals))))
                    frames.extend(dict(**keys,lead=t+1,mse=v1,alignment=v2,energy=v3) for t,(v1,v2,v3) in enumerate(ts))
    slug=f'{kind}_{mode}_{seed}'
    pd.DataFrame(windows).to_csv(ROOT/(slug+'_windows.csv.gz'),index=False)
    pd.DataFrame(frames).to_csv(ROOT/(slug+'_frames.csv.gz'),index=False)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=['history','native','misplaced','pixel'])
    parser.add_argument('--mode',default='full',choices=['full','external','norms','mean_history','last_only','current'])
    parser.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    parser.add_argument('--steps',type=int,default=1200)
    args=parser.parse_args()
    device()
    tr,va=(torch.load(CACHE/(role+'.pt')) for role in ROLES[:2])
    for seed in args.seeds:
        checkpoint=fit(args.kind,args.mode,seed,tr,va,args.steps)
        score(args.kind,args.mode,seed,checkpoint,(args.kind,args.mode,seed)==('history','full',42))


if __name__=='__main__':
    main()
