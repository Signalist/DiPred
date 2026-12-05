"""Train-only calibration check for reference-amplitude normalization."""
import numpy as np
import pandas as pd
import torch
from ref_model import ROOT
from ref_train import dataset
from fit_state import device,probability

def coordinate(x,q):
    m=x.mean(2,keepdim=True)
    h=(x-m).square().mean((2,3,4),keepdim=True).clamp_min(1e-12).sqrt()
    a=(q-m).square().mean((2,3,4),keepdim=True).clamp_min(1e-12).sqrt()
    return m,h,a,(q-m)/a

@torch.inference_mode()
def main():
    device(); rows=[]
    for role in ('fit','source_selection'):
        d=dataset(role)
        p=torch.tensor(probability(d['rows']),device='cuda',dtype=torch.float32)
        for fam,q in d['refs'].items():
            m,h,a,u=coordinate(d['x'],q); target=d['y']-m;v=h*u
            if role=='fit' and fam=='direct':
                dot=(target*v).mean((2,3,4));en=v.square().mean((2,3,4))
                slope=((p@dot)/(p@en))[None,:,None,None,None]
            candidates=dict(reference=q,observed_energy=m+v,fit_amplitude=m+slope*v)
            for arm,pred in candidates.items():
                curve=(pred-d['y']).square().mean((1,3,4))
                for i,r in enumerate(d['rows']):
                    rows.append(dict(role=role,ref=fam,arm=arm,**r,mse=float(curve[i].mean()),early=float(curve[i,:5].mean()),late=float(curve[i,-5:].mean())))
    d=pd.DataFrame(rows)
    d.to_csv(ROOT/'ref_amplitude_probe_windows.csv.gz',index=False)
    g=d.groupby(['role','ref','arm','file'])[['mse','early','late']].mean().groupby(['role','ref','arm']).mean()
    g.to_csv(ROOT/'ref_amplitude_probe.csv')
    print(g.loc['source_selection','mse'].unstack()*1.e6,flush=True)
if __name__=='__main__':main()
