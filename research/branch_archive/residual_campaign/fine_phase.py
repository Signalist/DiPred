"""Counterfactual tile phase and separate mean/dynamic state interventions for frozen B."""
import argparse
import numpy as np
import pandas as pd
import torch
from common import load
from fine_point import load_fine, ROOT
from fit_state import load_split,device
from evaluate import metrics

def change(f,which):
    out=f.clone()
    # Packed trailing channel order is original feature, dy, dx; preserve all field margins jointly.
    a=f[...,128:].reshape(*f.shape[:-1],12,4,4)
    if which=='wrong_tile_phase':
        rolled=a.roll(shifts=(2,2),dims=(-2,-1))
        torch.testing.assert_close(a.mean((-1,-2)),rolled.mean((-1,-2)),atol=2e-6,rtol=1e-5)
        out[...,128:]=rolled.flatten(-3)
    elif which=='mean_only':
        out[...,128:]=a.mean(1,keepdim=True).expand_as(a).flatten(-3)
    elif which=='reverse_dynamics':
        out[...,128:]=a.flip(1).flatten(-3)
    else: raise ValueError(which)
    return out

@torch.inference_mode()
def main(a):
    device()
    m=load_fine('fine',42,tag=a.tag)
    rows=[]
    for r in ['source_selection','development','historical']:
        data,raw=load(r),load_split(r)
        for j in range(0,len(data['rows']),4):
            sl=slice(j,j+4)
            z,f,v,t=(q[sl].cuda() for q in (data['z'],raw['f'],data['base'],raw['y']))
            matched=m(z,f)
            for arm in ['matched','wrong_tile_phase','mean_only','reverse_dynamics']:
                d=matched if arm=='matched' else m(z,change(f,arm))
                met,_=metrics(v+d,t,v)
                energy=(d-matched).square().mean((1,2,3,4))
                for ix,row in enumerate(data['rows'][sl]):
                    rows.append(dict(split=r,**row,condition=arm,increment_change_power=float(energy[ix]),
                        **{k:float(val[ix]) for k,val in met.items()}))
    data=pd.DataFrame(rows)
    data.to_csv(ROOT/f'fine_phase_windows{a.tag}.csv.gz',index=False)
    data.groupby(['split','condition','file'])[['mse','mean_field','within','first','late','increment_change_power']].mean().groupby(['split','condition']).mean().to_csv(ROOT/f'fine_phase_summary{a.tag}.csv')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='_long')
    main(p.parse_args())
