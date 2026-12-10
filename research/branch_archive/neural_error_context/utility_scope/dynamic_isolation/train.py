"""Source fit of mean-preserving signed residual images and matched controls."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
REVERSE=HERE.parent/'reverse_observer'
sys.path.insert(0,str(REVERSE))
import fit_spatial as spatial
from issued import bundle
from spatial_cycle import SpatialRepair
from fit_reverse import rates
from fit_state import device
from ordinary import makeunits
from state_data import file_hash
from physical_metrics import rows as physical

ARMS=('signed','absolute','none','history')


class MeanPreserving(SpatialRepair):
    def forward(self,x,z,aux,center):
        dv=super().forward(x,z,aux,center)-center
        return center+(dv-dv.mean(2,keepdim=True))


def configure(roles):
    packs={r:bundle(r) for r in roles}
    sets={}
    for role,p in packs.items():
        signed,_=spatial.data(role,'signed',p)
        hist,center=spatial.data(role,'history',p)
        sets[role]=[*p['data'],signed,hist,center]
    return sets,packs


def batch(data,arm,index):
    x,z,y,a,h,c=data
    images=h if arm=='history' else a
    return [s[index].cuda() for s in (x,z,y,images,c)]


@torch.no_grad()
def validation(model,sets,meta,emit=False):
    rows=[]
    for role,items in meta.items():
        for i in range(0,len(items),6):
            part=slice(i,i+6)
            x,z,y,a,c=batch(sets[role],model.arm,part)
            p=model(x,z,a,c)
            err=(p-y).square()
            base=(c-y).square()
            baseline=(z[:,:,0]-y).square()
            values=[err,base,baseline,err[:,:,:1],err[:,:,:5],err[:,:,-5:]]
            mean_gap=(p.mean(2)-c.mean(2)).abs().max().item()
            if mean_gap>1e-6:raise RuntimeError(mean_gap)
            if emit:
                rows.extend(dict(r,role=role) for r in physical(items[part],model.arm,p,y,c))
                continue
            box=torch.stack([v.flatten(1).mean(1) for v in values],1).tolist()
            for row,vec in zip(items[part],box):
                rows.append(dict(row,role=role,**dict(zip(('mse','center','ff6','first','first5','last5'),vec))))
    tab=pd.DataFrame(rows)
    if emit:return tab
    t=tab.groupby(['role','domain','file'])[['mse','ff6']].mean().groupby(['role','domain']).mean()
    return float(np.log((t.mse/t.ff6).groupby('role').mean()).mean()),tab


def run(arms,seed,steps):
    device()
    sets,packs=configure(spatial.TRAIN+spatial.VAL)
    meta={r:p['rows'] for r,p in packs.items()}
    prob={r:rates(meta[r]) for r in spatial.TRAIN}
    unit={r:torch.tensor(pd.DataFrame(meta[r]).domain.map(makeunits(packs[r])).to_numpy(),device='cuda') for r in spatial.TRAIN}
    val={r:meta[r] for r in spatial.VAL}
    for arm in arms:
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        model=MeanPreserving(arm).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.0008)
        tag=f'{arm}_{seed}_{steps}'
        checkpoint=HERE/(tag+'.pt')
        best=np.inf;logs=[]
        for k in range(steps+1):
            rec=dict(step=k)
            if k%150==0 or k==steps:
                c,t=validation(model,sets,val);rec['criterion']=c
                if k==0:assert np.array_equal(t.mse.to_numpy(),t.center.to_numpy())
                if c<best:
                    best=c
                    torch.save(dict(arm=arm,weights=model.state_dict(),step=k,seed=seed,budget=steps),checkpoint)
                    t.to_csv(HERE/(tag+'_windows.csv.gz'),index=False)
            if k<steps:
                loss=[];stats=[]
                for r in spatial.TRAIN:
                    idx=rng.choice(len(prob[r]),4,p=prob[r])
                    x,z,y,a,c=batch(sets[r],arm,idx)
                    p=model(x,z,a,c)
                    e=(p-y).square()
                    loss.append((e.flatten(1).mean(1)/unit[r][idx]).mean())
                    stats.append(torch.stack([v.mean() for v in (e,e[:,:,:1],e[:,:,:5],e[:,:,-5:],(p-c).square(),(p-c)*(y-c))]))
                risk=torch.stack(loss).mean()
                opt.zero_grad()
                risk.backward()
                hidden=float(model.hist[0].weight.grad.norm())
                if k==1:assert hidden>0
                rec.update(hidden_grad=hidden,grad=float(nn.utils.clip_grad_norm_(model.parameters(),3)),objective=float(risk))
                rec.update(zip(('mse','first','first5','last5','energy','dot'),torch.stack(stats).mean(0).tolist()))
                opt.param_groups[0]['lr']=.0008 if k<steps*2/3 else .0002
                opt.step()
            logs.append(rec)
        pd.DataFrame(logs).to_csv(HERE/(tag+'_curve.csv'),index=False)
        model.load_state_dict(torch.load(checkpoint,map_location='cuda')['weights'])
        validation(model,sets,val,emit=True).assign(seed=seed,budget=steps).to_csv(HERE/(tag+'_leads.csv.gz'),index=False)
        print(tag,best,flush=True)
    files=[REVERSE/(k+'_identity.json') for k in meta]+[REVERSE/'expanded_hist_affine_42_1200.pt',REVERSE/'reverse_expanded.pt',Path(__file__)]
    (HERE/f'identity_{seed}_{steps}.json').write_text(json.dumps({str(f.name):file_hash(f) for f in files},indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--steps',type=int,default=1200)
    a=p.parse_args()
    run(a.arms,a.seed,a.steps)
