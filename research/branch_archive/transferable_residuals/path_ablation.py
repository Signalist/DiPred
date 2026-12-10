"""Keep the centre and model fixed, retrain only the two small coefficients after each intervention."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from common import legal
from fit_state import device
from path_training import data,fit2,physical
from mean.mean_model import restore
from law import Law
from biv_defect import direction,restore_evolution
from external_data import ROOT,CACHE
from physical_metrics import rows
from state_data import file_hash


def projections(delta,w,z):
    # Split the defect into parallel and orthogonal spatial vectors for each lead.
    bminusv=-.02*z[:,82:122].reshape_as(w)
    p=w
    axes=(-1,-2,-4)
    def along(v,h):
        coef=(v*h).sum(axes,keepdim=True)/h.square().sum(axes,keepdim=True).clamp_min(1e-18)
        return coef*h
    second=bminusv-along(bminusv,p)
    amp=along(delta,p)+along(delta,second)
    avg=delta.mean(2,keepdim=True)
    return dict(full=delta,mean_only=avg.expand_as(delta),fluct_only=delta-avg,
                amp=amp,non_amp=delta-amp,reverse=delta.flip([2]),shift=delta.roll((8,16),(-2,-1)))


@torch.inference_mode()
def run():
    device();law=Law('separable')
    led=[]
    for seed in [42,43,44]:
        b=restore('biv',seed,2250);op=restore_evolution(seed)
        z,x,v,w,e,meta=data('fit',b,law)
        delta=torch.cat([direction('evolution',z[i:i+4],w[i:i+4],op,None) for i in range(0,len(z),4)])
        inputs=(z,None,None,e,meta)
        beta={k:fit2(inputs,w,t) for k,t in projections(delta,w,z).items()}
        (ROOT/f'path_retrained_{seed}.json').write_text(json.dumps({k:v.tolist() for k,v in beta.items()},indent=2)+'\n')
        del z,x,v,w,e,delta,inputs
        for phase in ['confirm','reserve','foil']:
            for r in json.loads((ROOT/f'{phase}_cache.json').read_text())['records']:
                f=CACHE/phase/r['cache'];assert file_hash(f)==r['sha256'];d=torch.load(f,map_location='cuda')
                z=legal(d['x'],d['b'],d['v']);w=b.location(z,law.scale(z))
                delta=direction('evolution',z,w,op,None);info=[dict(phase=phase,split=r['domain'],group=r['group'],file=r['file'],origin=o,seed=seed) for o in r['origins']]
                for k,term in projections(delta,w,z).items():
                    pred=d['v']+physical(w,term,beta[k])
                    led+=rows(info,k,pred,d['y'],d['v'])
    df=pd.DataFrame(led);df.to_csv(ROOT/'path_ablation_leads.csv.gz',index=False)
    df.groupby(['phase','split','file','arm']).mse.mean().groupby(['phase','split','arm']).mean().unstack().to_csv(ROOT/'path_ablation_summary.csv')


if __name__=='__main__':run()
