"""Separate the opportunity from learning a gate: never optimize a blend on held-out truth."""
import numpy as np
import pandas as pd
import torch
from ref_train import dataset
from ref_law import law_load
from fit_state import device,probability
from ref_model import ROOT
from evaluate import metrics

def roll(m,x):
    a,b,c=x[:,:,-3:].unbind(2)
    seq=[]
    for _ in range(20):
        n=m(a,b,c);seq.append(n);a,b,c=b,c,n
    return torch.stack(seq,2)
def local(m,x,q):
    prefix=torch.cat((x[:,:,-3:],q),2)
    taps=[prefix[:,:,i:i+20].transpose(1,2).flatten(0,1) for i in range(3)]
    return m(*taps).reshape(len(x),20,2,32,64).transpose(1,2)
@torch.inference_mode()
def main():
    device()
    m=law_load().cuda().to(memory_format=torch.channels_last)
    coefs={}
    rows=[]
    for role in ('fit','source_selection'):
        d=dataset(role); p=torch.tensor(probability(d['rows']),device='cuda',dtype=torch.float64)
        q=d['refs']['direct']; y=d['y'];x=d['x']
        fields=dict(roll=torch.cat([roll(m,b) for b in x.split(8)]),local=torch.cat([local(m,x[i:i+8],q[i:i+8]) for i in range(0,len(x),8)]))
        for fam,forecast in fields.items():
            delta=forecast-q;t=y-q
            dot=(delta*t).mean((1,3,4)).double();power=delta.square().mean((1,3,4)).double()
            if role=='fit':
                coefs[fam]=((p@dot).sum()/(p@power).sum()).float()
            pred={'reference':q,'operator':forecast,'fit_scalar':q+coefs[fam]*delta}
            for label,v in pred.items():
                met,lead=metrics(v,y,q)
                for i,r in enumerate(d['rows']):
                    rows.append(dict(role=role,**r,operator=fam,head=label,coef=float(coefs[fam]),**{k:float(a[i]) for k,a in met.items()}))
    d=pd.DataFrame(rows)
    d.to_csv(ROOT/'ref_law_probe_windows.csv.gz',index=False)
    t=d.groupby(['role','operator','head','file'])[['mse','first','early','late','within','coef']].mean().groupby(['role','operator','head']).mean()
    t.to_csv(ROOT/'ref_law_probe.csv')
    print(t.to_string())
if __name__=='__main__':main()
