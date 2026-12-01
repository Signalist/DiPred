"""Check the global shrinkage multiplier on foreground errors conditional on discrepancy magnitude and lead."""
import argparse

import numpy as np
import pandas as pd
import torch

from analog import Templates
from .data import ROOT, Episodes, groups
from .prefix_posterior import Posterior, inputs
from wake_audit.evaluate import configure

SPANS = ((0,20), (20,80), (80,200), (200,400))


@torch.inference_mode()
def extract(role):
    data = Episodes('dipred', role)
    ts = Templates()
    tiles, bank = inputs()
    state = Posterior('coherent', tiles, bank['cov'])
    state.capture = True
    amplitude = Posterior('coherent_amplitude', tiles, bank['cov'])
    fixed = torch.load(ROOT/'weights/prefix_global_gain.pt',map_location='cuda')['gain']
    rows = []
    for batch in groups(data.cases(400, role),4):
        x = data.load(batch,0)
        ref = ts.context(x,[r['group'] for r in batch] if role=='fit' else None)
        state.initialize(x,ref,20)
        amplitude.initialize(x,ref,20)
        prediction = state.local_increment.squeeze(2)
        previous = state.projected_mean.squeeze(2)
        power = prediction.square().mean((-2,-1))
        speed = ref[4]
        a = data.load(batch,400)
        for lo,hi in SPANS:
            target = a[:,:,20+lo:20+hi].mean(2)-previous
            dot = (prediction*target).mean((-2,-1))
            energy = target.square().mean((-2,-1))
            for i,r in enumerate(batch):
                for c in range(2):
                    rows.append(dict(file=r['file'],condition=r['re'],origin=r['start'],component=c,lo=lo+1,hi=hi,
                                     speed=float(speed[i]),power=float(power[i,c]),dot=float(dot[i,c]),zero_mse=float(energy[i,c]),
                                     conditional=float(state.global_gain[i,c,0]),amplitude=float(amplitude.global_gain[i,c,0]),
                                     fixed=float(fixed[c])))
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/'results'/f'prefix_gain_{role}.csv.gz',index=False)
    return df


def design(frame, conditional):
    speed = frame.speed.to_numpy()
    magnitude = np.log((frame.power/speed**2).clip(1.e-12)).to_numpy()
    cols = [np.ones(len(frame)),magnitude,magnitude**2,np.log(speed)]
    for lo,_ in SPANS[1:]:
        cols.append((frame.lo==lo+1).to_numpy().astype(float))
    if conditional:
        cols.append(frame.conditional.to_numpy())
    return np.stack(cols,axis=1)


def evaluate(train, dev):
    for label, use_gain in [('fit_amplitude_lead',False),('fit_add_conditional',True)]:
        dev[label] = np.nan
        for c in range(2):
            tr,mask=train[train.component==c],dev.component==c
            x=design(tr,use_gain);z=design(dev[mask],use_gain)
            mu=x.mean(0);sd=x.std(0).clip(1.e-7);mu[0]=0;sd[0]=1
            x=(x-mu)/sd;z=(z-mu)/sd
            # Conditional least squares for the physical bias field. Source speed normalizes the cases.
            w=tr.power.to_numpy()/tr.speed.to_numpy()**2
            xy=tr['dot'].to_numpy()/tr.speed.to_numpy()**2
            gram=x.T@(w[:,None]*x)
            penalty=.02*np.diag(gram)+1.e-9;penalty[0]=1.e-9
            beta=np.linalg.solve(gram+np.diag(penalty),x.T@xy)
            dev.loc[mask,label]=np.clip(z@beta,0,1)
    summaries=[]
    for k in ['fixed','amplitude','conditional','fit_amplitude_lead','fit_add_conditional']:
        gain=dev[k]
        tmp=dev.assign(mse=dev.zero_mse-2*gain*dev['dot']+gain**2*dev.power,
                       realized_improvement=2*gain*dev['dot']-gain**2*dev.power,
                       sign_win=(2*gain*dev['dot']>gain**2*dev.power).astype(float))
        z=tmp.groupby(['lo','hi','condition','file'])[['mse','realized_improvement','sign_win']].mean().groupby(level=['lo','hi','condition']).mean()
        summaries.append(z.reset_index().assign(rule=k))
    pd.concat(summaries).to_csv(ROOT/'results/prefix_gain_dev_rules.csv',index=False)
    dev.to_csv(ROOT/'results/prefix_gain_dev_scored.csv.gz',index=False)
    print(pd.concat(summaries).groupby('rule').mse.mean().to_string(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--reuse',action='store_true')
    a=p.parse_args()
    configure('cuda')
    if a.reuse:
        train,dev=(pd.read_csv(ROOT/'results'/f'prefix_gain_{r}.csv.gz') for r in ['fit','dev'])
    else:
        train,dev=(extract(r) for r in ['fit','dev'])
    evaluate(train,dev)
