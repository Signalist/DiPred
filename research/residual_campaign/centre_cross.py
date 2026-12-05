"""Isolate change of issued location from change of the error being corrected.

Within-file counterfactual diagnosis after the external panel was opened.
Identical Gaussian widths for each row; all estimates are issued before scoring.
"""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from budget_lib import restored,WidthVelocity
from common import legal
from fit_state import device
from law import Law,gaussian,matrix
from queries import query,linear_weights
from state_data import file_hash
from transfer import CACHE,ROOT
from transport import draw


@torch.inference_mode()
def run():
    device()
    law=Law('separable')
    models={42:restored('correlated',72,'full',4800),43:WidthVelocity(72).cuda().eval()}
    models[43].load_state_dict(torch.load(ROOT/'budget_correlated_72_full_seed43_4800.pt')['weights'])
    units=torch.load(ROOT.parent/'conditional_residual_transport/audit_scalar.pt',map_location='cuda')['query_unit'][:3]
    w=linear_weights('cuda')[:3]
    out=[]
    for j,r in enumerate(json.loads((ROOT/'transfer_cache.json').read_text())['rows']):
        path=CACHE/r['cache']; assert file_hash(path)==r['sha256']
        p=torch.load(path,map_location='cuda')
        refs={'direct':p['v'],'native':p['b'],'fno':p['fno']}
        # FNO is included as a second issued context and evaluated on its own target.
        for issued,v in refs.items():
            b=p['fno'] if issued=='fno' else p['b']
            z=legal(p['x'],b,v);s=law.scale(z)
            sigma=matrix(s[:,None]*w)
            sd=((law.cy@sigma@law.tx)*sigma).sum((-1,-2)).clamp_min(1e-16).sqrt()
            noise=law.sample(s,16,torch.Generator(device='cuda').manual_seed(150602+j))
            e0=torch.cat((noise,-noise))
            for seed,model in models.items():
                generated=draw(model,z,s,e0,4)
                m=query(generated.mean(0))[:,:3]
                for target,reference in refs.items():
                    if (target=='fno')!=(issued=='fno'): continue
                    err=query(p['y']-reference)[:,:3]
                    offset=query(p['v']-p['b'])[:,:3]
                    width=gaussian(err-m,sd)/units;zero=gaussian(err,sd)/units
                    for i,origin in enumerate(r['origins']):
                        for qi in range(3):
                            to_float=lambda x:float(x[i,qi])
                            out.append(dict(split=r['domain'],file=r['file'],origin=origin,seed=seed,issued=issued,
                               target=target,query=qi+1,truth=to_float(err),mean=to_float(m),sd=to_float(sd),
                               query_unit=float(units[qi]),offset=to_float(offset),pred_crps=to_float(width),zero_crps=to_float(zero),
                               twice_alignment=to_float(2*m*err/units.square()),power=to_float(m.square()/units.square()),
                               centre_overlap=to_float(2*m*offset/units.square())))
    raw=pd.DataFrame(out)
    raw.to_csv(ROOT/'centre_cross_windows.csv.gz',index=False)
    byfile=raw.groupby(['split','file','issued','target','seed']).mean(numeric_only=True).reset_index()
    summ=byfile.groupby(['split','issued','target']).mean(numeric_only=True)
    summ['crps_gain']=100*(1-summ.pred_crps/summ.zero_crps)
    summ['net_mse_gain_in_query_units']=summ.twice_alignment-summ.power
    summ.to_csv(ROOT/'centre_cross_summary.csv')
    tab=byfile.groupby(['split','file','issued','target']).mean(numeric_only=True)
    direct=tab.xs('direct',level='target');native=tab.xs('native',level='target')
    diff=(native.twice_alignment-direct.twice_alignment-direct.centre_overlap).abs().max()
    assert diff < 2e-4, diff
    print(summ[['crps_gain','twice_alignment','power','centre_overlap']].round(3), 'identity error',float(diff))


if __name__=='__main__':run()
