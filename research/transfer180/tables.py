"""Publish comparisons against the locked reference, old reference and matched interventions."""
import numpy as np
import pandas as pd
from .summarize import paired
from .score import compare
from .common import *

def cards():
    lock=load(HERE/'protocol/deploy.json');scores=[];contrasts=[]
    for task in 'AB':
        d=RESULTS/task
        tr=pd.read_csv(d/'trajectory-seed.csv.gz').groupby(['domain','file','arm']).issued.mean().unstack('arm')
        raw=tr.groupby('domain').mean()
        seg=pd.read_csv(d/'segments.csv');tails=seg[seg.segment=='tail'].pivot(index='domain',columns='arm',values='mse')
        ref=lock[task]['reference'];old='A2-spectral' if task=='A' else 'patch'
        simple='anchor72' if task=='A' else 'simple72_adam'
        def val(arm):return dict(domain=raw[arm].to_dict(),tail=tails[arm].to_dict())
        for n in raw:
            out=compare(task,val(n),val(ref));ratios=out['ratios']
            dom=raw.loc[list(DOMAINS)]
            scores.append(dict(task=task,arm=n,role=','.join(k for k in ['primary','reference','examined'] if lock[task][k]==n),
                 mse=out['physical_mse'],J=out['J'],worst=out['worst'],worst_domain=max(ratios,key=ratios.get),
                 absolute_ratio=out['absolute_ratio'],tail_ratio=out['tail_ratio'],all_gates=all(out['gate'].values()),
                 vs_native=100*(1-dom[n]/dom.native).mean(),vs_old=100*(1-dom[n]/dom[old]).mean(),
                 vs_simple=100*(1-dom[n]/dom[simple]).mean(),**{domain:raw.loc[domain,n] for domain in raw.index}))
        named=[('closed_stop2','closed_native'),('closed_grad2','closed_stop2'),('closed_grad3','closed_stop3'),
               ('compact_stop','compact_native'),('compact_grad','compact_stop'),('split_dual','split_equal'),
               ('split_dual','split_tied'),('split_dual','split_stop'),('anchor72','simple72')] if task=='A' else [
               ('readout_cum','readout_frozen'),('readout_last','readout_frozen'),('readout_prefix','readout_frozen'),
               ('readout_window','readout_frozen'),('readout_cum','patch72_adam'),('patch72_adam','patch72'),
               ('simple72_adam','simple72'),('next_group','support_group'),('next_shared','support_shared'),
               ('next_nested','support_nested'),('next_nested','next_group')]
        named+= [(n,r) for n in raw for r in dict.fromkeys([ref,old,'native',simple])]
        for left,right in dict.fromkeys(named):
            if left in raw and right in raw:
                contrasts.extend([dict(task=task,left=left,right=right,**x) for x in paired(tr,left,right)])
    pd.DataFrame(scores).to_csv(RESULTS/'summary.csv',index=False)
    pd.DataFrame(contrasts).to_csv(RESULTS/'contrasts.csv',index=False)
if __name__=='__main__':cards()
