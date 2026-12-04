"""Recalculate paired original evidence from locked per-origin arrays, re-issue representative forecasts."""
import numpy as np
import pandas as pd
import torch
from .core import *
from research.residual_mechanism.common import OUT as SHORT

@torch.no_grad()
def main():
    configure()
    rows=[]
    for role in ('assessment','confirmation'):
        for seed in SEEDS:
            names=['trajectory_direct','trajectory_direct_detach','trajectory_no_initial','simple','direct_common_closed','native']
            if seed==42:names.append('corr')
            for name in names:
                with np.load(LONG/'leads'/f'{role}-20-{name}-{seed}.npz') as d:
                    r={k:d[k].mean(dtype='d') for k in ['mse','base','error_mean','error_fluct']}
                    assert abs(r['mse']-r['error_mean']-r['error_fluct'])<2e-10
                    rows.append(dict(role=role,seed=seed,model=name,**r))
    pd.DataFrame(rows).to_csv(OUT/'prior-replay.csv',index=False)
    checks={}
    for method in ('transport','direct'):
        a=[]
        for seed in SEEDS:
            with np.load(SHORT/f'lead-confirmation-{seed}.npz') as z: a.append([z['SimpleRes.mse'].mean(dtype='d'),z[method+'.mse'].mean(dtype='d')])
        base,mse=np.mean(a,0);checks['short_'+method]=100*(1-mse/base)
    for s,method in [(1,'single_direct'),(20,'trajectory_direct')]:
        checks[str(s)]=float(np.mean([np.load(LONG/'leads'/f'confirmation-{s}-{method}-{seed}.npz')['mse'].mean(dtype='d') for seed in SEEDS]))
    h,_,y,_=get('selection');h=h[:3].cuda();e=Engine(42)
    for m,k in [('mean318','trajectory_direct'),('corr','corr'),('simple','simple')]:
        fields=list(e.issue(h,10,m))
        pred=torch.stack([z[-1] for z in fields],1)
        scores=(y[:3].cuda()-pred).square().mean((-1,-2)).transpose(1,2).flatten(2,3).cpu().numpy()
        old=np.load(LONG/'leads'/f'selection-20-{k}-42.npz')['mse'][:3]
        diff=float(abs(scores-old).max());assert diff<2e-8
        checks[m+'_reissue_max']=diff
        if m=='mean318':
            checks['head_time_range']=max((z[3]-z[3][:,:,:1]).abs().max().item() for z in fields)
            checks['fixed_input_center_difference']=max((center(z[2])-center(z[4])).abs().max().item() for z in fields)
    write_json(OUT/'prior-checks.json',checks)
    print(checks,flush=True)
if __name__=='__main__':main()
