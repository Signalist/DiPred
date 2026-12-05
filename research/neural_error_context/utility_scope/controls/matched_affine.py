"""Control using the identical objective, sampler and schedule of dynamics/train.py."""
import argparse
import csv
import json
import time
import numpy as np
import torch
from affine_stack import Affine
from train_controls import weights,batches,data,score
from seven_bank import HERE,ROLES
from fit_state import device

def scales(ds):
    vectors=[]
    for i in range(0,len(ds['rows']),8):
        _,b,y=batches(ds,slice(i,i+8))
        vectors.append((b-y.unsqueeze(2)).square().mean((1,3,4,5)).cpu().numpy())
    a=np.concatenate(vectors);p=weights(ds['rows'])
    dom=np.array([r['domain'] for r in ds['rows']])
    dic={k:float(np.average(a[dom==k],weights=p[dom==k],axis=0).min()) for k in sorted(set(dom))}
    return torch.tensor([dic[k] for k in dom],device='cuda',dtype=torch.float32),dic

def fit(seed,nsteps,ds,scales):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    net=Affine().cuda();torch.nn.init.zeros_(net.logits[-1].weight);torch.nn.init.zeros_(net.logits[-1].bias)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    probs={r:weights(d['rows']) for r,d in ds.items()}
    best=np.inf;tag=f'affine_matched_{seed}_{nsteps}';start=time.perf_counter()
    with (HERE/f'{tag}_curve.csv').open('w') as f:
        cw=csv.writer(f);cw.writerow(['update','physical_mse','scaled_loss','grad','val_normalized','val_absolute','wall_seconds'])
        for step in range(nsteps+1):
            c=absolute=np.nan
            if step%150==0:
                absolute,parts=score(net,ds)
                obj=[np.mean([parts[k]/v for k,v in scales[r][1].items()]) for r in ROLES[2:]]
                c=np.log(obj).mean()
                if c<best:
                    best=c;torch.save(dict(weights=net.state_dict(),selected=step,budget=nsteps,seed=seed,criterion=c,best_physical=absolute,parts=parts),HERE/f'{tag}.pt')
            loss=phys=grad=np.nan
            if step<nsteps:
                loss=[];phys=[]
                for r in ROLES[:2]:
                    ix=rng.choice(len(probs[r]),6,p=probs[r])
                    x,b,y=batches(ds[r],ix)
                    per=(net(x,b)-y).square().mean((1,2,3,4))
                    loss.append((per/scales[r][0][ix]).mean());phys.append(float(per.detach().mean()))
                loss=torch.stack(loss).mean();opt.zero_grad();loss.backward()
                grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),3))
                opt.param_groups[0]['lr']=.0015 if step<nsteps*2/3 else .0004
                opt.step();loss=float(loss.detach());phys=np.mean(phys)
            cw.writerow([step,phys,loss,grad,c,absolute,time.perf_counter()-start])
            if step%150==0:f.flush();print(tag,step,c,absolute,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,default=42);a.add_argument('--steps',type=int,required=True,choices=[1200,2400]);o=a.parse_args()
    device();torch.set_num_threads(1);ds={r:data(r) for r in ROLES};scale={r:scales(d) for r,d in ds.items()}
    (HERE/'matched_scales.json').write_text(json.dumps({r:s[1] for r,s in scale.items()},indent=2)+'\n')
    fit(o.seed,o.steps,ds,scale)
