"""Freeze all rotations of a seed before scoring a destination family for that seed."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from risk_data import HERE,FAMILIES,HOLDS,device,sha
from risk_train import tags,group_pack,batch,history_prediction
from risk_model import model
from physical_metrics import rows as physical


def register(seed,steps,rotations,route,scope):
    paths={}
    for fold in rotations:
        group={}
        arms=('full_legacy','hist_legacy') if scope=='legacy' else ('full_erm','full_robust','hist_erm','hist_robust')
        for arm in arms:
            tag=tags(route,fold,arm,seed,steps)
            ck=HERE/(tag+'.pt')
            rec=json.loads((HERE/(tag+'_receipt.json')).read_text())
            assert rec['weight_sha']==sha(ck)
            assert rec['active']==[g for g in FAMILIES if g!=fold]
            if fold!='all':
                assert fold not in rec['active']
            group[arm]=rec
        assert len({r['order_sha'] for r in group.values()})==1
        assert len({r['params'] for r in group.values()})==1
        paths[fold]=group
    path=HERE/f'{route}_{scope}_{seed}_{steps}_freeze.json'
    if path.exists():
        assert json.loads(path.read_text())==paths
    else:
        path.write_text(json.dumps(paths,indent=2)+'\n')
    return paths


@torch.no_grad()
def get_outputs(net,x,bank,y,h,history,route):
    n,c,j,t,hh,ww=bank.shape
    captured=[]
    hook=net.logits.register_forward_hook(lambda mod,inp,out:captured.append(out))
    p=net(x,bank);hook.remove()
    raw=captured[0].view(n,t,c,j,hh,ww).softmax(3).transpose(1,2).transpose(2,3)
    coefficients=4.5*raw-3.5/j
    assert torch.allclose((coefficients*bank).sum(2),p,rtol=.001,atol=2e-5)
    ix=[4,5,6] if route=='issued' else [5,6]
    if history:
        fixed=p;masked=p
        mass=torch.zeros(n,c,t,hh,ww,device=x.device)
    else:
        mass=coefficients[:,:,ix].sum(2)
        contrast=(coefficients[:,:,ix]*(bank[:,:,ix]-h[:,:,None])).sum(2)
        fixed=p-contrast
        changed=bank.clone();changed[:,:,ix]=h[:,:,None]
        masked=net(x,changed)
    return p,fixed,masked,mass


def score(route,scope,seed,steps):
    rotations=list(HOLDS) if scope=='rotations' else ['all']
    regs=register(seed,steps,rotations,route,scope)
    rows=[];causal=[];mixes=[]
    for fold in rotations:
        ref=json.loads((HERE/f'{route}_{fold}_reference.json').read_text())
        models={}
        for arm,rec in regs[fold].items():
            m=model().cuda().eval().requires_grad_(False)
            m.load_state_dict(torch.load(HERE/(rec['tag']+'.pt'),map_location='cpu')['weights'])
            models[arm]=m
        for g in FAMILIES:
            status='held' if g==fold else 'seen'
            d=group_pack(g,'val',route)
            for i in range(0,len(d['rows']),6):
                sl=slice(i,i+6);x=d['x'][sl];y=d['y'][sl]
                h=history_prediction(d['h'][sl],ref['history_coefficients'])
                meta=[dict(**v,fold=fold,seed=seed,status=status,route=route) for v in d['rows'][sl]]
                issued={}
                for arm,m in models.items():
                    hist=arm.startswith('hist')
                    _,bank,_=batch(d,sl,route,hist)
                    p,fixed,masked,mass=get_outputs(m,x,bank,y,h,hist,route)
                    issued[arm]=p
                    rows.extend(physical(meta,arm,p,y,h))
                    mse=lambda pred:(pred-y).square().flatten(1).mean(1)
                    delta=p-fixed
                    v=torch.stack((mse(fixed),mse(masked),mse(p),delta.square().flatten(1).mean(1),
                        (delta*(y-fixed)).flatten(1).mean(1),mass.flatten(1).mean(1),mass.abs().flatten(1).mean(1)),1).tolist()
                    for row,values in zip(meta,v):
                        causal.append(dict(**row,arm=arm,**dict(zip(('frozen_gate_mask','recomputed_mask',
                          'mse','component_energy','component_dot','mean_native_weight','abs_native_weight'),values))))
                for mode in (('legacy',) if scope=='legacy' else ('erm','robust')):
                    f=issued['full_'+mode];h0=issued['hist_'+mode];delta=f-h0
                    vals=torch.stack(((h0-y).square().flatten(1).mean(1),
                        (delta*(y-h0)).flatten(1).mean(1),delta.square().flatten(1).mean(1),
                        (f-y).square().flatten(1).mean(1)),1).tolist()
                    for row,(hist_mse,dot,en,full_mse) in zip(meta,vals):
                        assert abs(full_mse-(hist_mse-2*dot+en))<max(1e-8,full_mse*2e-5)
                        mixes.append(dict(**row,mode=mode,history_mse=hist_mse,dot=dot,energy=en,full_mse=full_mse))
                for name,p in ([] if scope=='legacy' else [('history_reference',h),('native',d['b'][sl]),('original_direct',d['v'][sl])]):
                    rows.extend(physical(meta,name,p,y,h))
            del d
    stem=f'{route}_{scope}_{seed}_{steps}'
    pd.DataFrame(rows).to_csv(HERE/(stem+'_leads.csv.gz'),index=False)
    pd.DataFrame(causal).to_csv(HERE/(stem+'_weights.csv.gz'),index=False)
    pd.DataFrame(mixes).to_csv(HERE/(stem+'_mix.csv.gz'),index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--route',choices=['clean','issued'],default='clean')
    p.add_argument('--scope',choices=['rotations','all','legacy'],default='rotations')
    p.add_argument('--seed',type=int,default=42);p.add_argument('--steps',type=int,default=900)
    a=p.parse_args();device();score(a.route,a.scope,a.seed,a.steps)
