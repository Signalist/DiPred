"""Same initializations/sampling/optimization as both deployed reference fits."""
import argparse
import hashlib
import importlib.util
import json
import numpy as np
import pandas as pd
import torch
from core import HERE,SCOPE,history_slots,representation,Affine,Increment,file_hash
from fit_state import device
from train_controls import data
from seven_bank import ROLES
from network import joint
from train_fixed import risk,evaluate,prob
import matched_affine

def phase1():
    spec=importlib.util.spec_from_file_location('fixed_history_source_recipe',matched_affine.__file__)
    trainer=importlib.util.module_from_spec(spec);spec.loader.exec_module(trainer)
    trainer.HERE=HERE
    ds={r:data(r) for r in ROLES}
    scales=json.loads((SCOPE/'controls/matched_scales.json').read_text())
    for group in ds.values():
        group['bank']=history_slots(group['bank'])
    weighted={r:(torch.tensor([scales[r][row['domain']] for row in group['rows']],device='cuda'),scales[r]) for r,group in ds.items()}
    (HERE/'center_scale.json').write_text(json.dumps(scales,indent=2)+'\n')
    trainer.fit(42,1200,ds,weighted)

@torch.inference_mode()
def stats(role,model):
    ds=data(role);samples=[]
    for j in range(0,len(ds['rows']),8):
        ix=slice(j,j+8);x=ds['x'][ix].cuda();h=history_slots(ds['bank'][ix].cuda())
        f,p,_=representation(x,h,'full');p=p[...,7:,:];y=ds['y'][ix].cuda()
        e=joint(y-model(x,h));g=p@p.transpose(-1,-2)/p.shape[-1]
        d=(e[...,None,:]*p).mean(-1)
        samples.append([v.cpu() for v in (f,g,d,e.square().mean(-1))])
    return dict(meta=ds['rows'],parts=[torch.cat(a) for a in zip(*samples)])

def phase2(seeds):
    cp=HERE/'affine_matched_42_1200.pt';before=file_hash(cp)
    model=Affine().cuda().eval();model.load_state_dict(torch.load(cp)['weights']);model.requires_grad_(False)
    ds={r:stats(r,model) for r in ROLES}
    valid={r:ds[r] for r in ROLES[2:]};scales={};weights={};scalelog={}
    for r,g in ds.items():
        df=pd.DataFrame(g['meta']);df['e']=g['parts'][-1].flatten(1).mean(1).numpy()
        b=df.groupby(['domain','file']).e.mean().groupby('domain').mean()
        scalelog[r]={domain:float(value) for domain,value in b.items()}
        scales[r]=torch.tensor(df.domain.map(b).to_numpy(),device='cuda')
        weights[r]=prob(g['meta'])
    (HERE/'increment_scale.json').write_text(json.dumps(scalelog,indent=2)+'\n')
    for seed in seeds:
        torch.manual_seed(seed);rng=np.random.default_rng(seed);net=Increment('signed').cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.0015)
        best=np.inf;records=[]
        for step in range(1201):
            row=dict(step=step)
            if step%150==0:
                criterion,table=evaluate(net,valid);row['criterion']=criterion
                if step==0:assert np.array_equal(table.mse.to_numpy(),table.base.to_numpy())
                if criterion<best:
                    best=criterion;torch.save(dict(weights=net.state_dict(),mode='signed',seed=seed,step=step,budget=1200,center_sha=before),HERE/f'signed_{seed}_1200.pt')
                    table.to_csv(HERE/f'signed_{seed}_1200_windows.csv',index=False)
                print('signed',seed,step,criterion,flush=True)
            if step<1200:
                losses=[];raw=[]
                for role in ROLES[:2]:
                    ix=rng.choice(len(weights[role]),6,p=weights[role])
                    loss,dot,energy,base=risk(net,ds[role],ix)
                    losses.append((loss.flatten(1).mean(1)/scales[role][ix]).mean());raw.append((loss.mean(),dot.mean(),energy.mean(),loss.flatten(1).mean(1).var(unbiased=False)))
                loss=torch.stack(losses).mean();opt.zero_grad();loss.backward()
                row['grad_hidden']=float(net.mlp[0].weight.grad.norm())
                if step==1:assert row['grad_hidden']>0
                grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),3))
                opt.param_groups[0]['lr']=.0015 if step<800 else .0004;opt.step()
                row.update(loss=float(loss),grad=grad,**dict(zip(('physical_mse','dot','energy','within_source_batch_risk_variance'),torch.stack([torch.stack(v) for v in raw]).mean(0).detach().cpu().tolist())))
            records.append(row)
        pd.DataFrame(records).to_csv(HERE/f'signed_{seed}_1200_curve.csv',index=False)
    assert file_hash(cp)==before

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['center','branch']);p.add_argument('--seeds',nargs='+',type=int,default=[42]);a=p.parse_args()
    device();torch.set_num_threads(1)
    if a.stage=='center':phase1()
    else:phase2(a.seeds)
