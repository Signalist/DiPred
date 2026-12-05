"""Causal prefix-only analogs. Rank each measured transition by closeness of its starting state."""
import pandas as pd
import torch
from torch.nn import functional as F
from ref_train import dataset
from ref_model import ROOT,UNIT
from fit_state import device,probability

def candidates(x,q):
    mean=x.mean(2,keepdim=True)
    scale=(x-mean).square().mean((2,3,4),keepdim=True).clamp_min(1e-12).sqrt()
    past=(x-mean)/scale
    forecast=(q-mean)/scale
    prev=torch.cat((past[:,:,-1:],forecast[:,:,:-1]),2)
    keys=past[:,:,:-1]
    # Local 3x3 squared two-component state mismatch, evaluated separately per horizon.
    diff=(prev[:,:,:,None]-keys[:,:,None]).square().mean(1)
    n,t,k,h,w=diff.shape
    dist=F.avg_pool2d(F.pad(diff.reshape(n*t*k,1,h,w),(1,1,1,1),mode='replicate'),3,1).reshape_as(diff)
    weights=(-dist/.35).softmax(2)
    velocity=x[:,:,1:]-x[:,:,:-1]
    prev_q=torch.cat((x[:,:,-1:],q[:,:,:-1]),2)
    def weighted(v):
        return torch.einsum('ntkhw,nckhw->ncthw',weights,v)
    return dict(successor=weighted(x[:,:,1:])-q,increment=prev_q+weighted(velocity)-q,
        unpaired=prev_q+weighted(velocity.roll(7,2))-q,unconditional=prev_q+velocity.mean(2,keepdim=True)-q)

@torch.inference_mode()
def main():
    device();rows=[];coef={}
    for role in ('fit','source_selection'):
        d=dataset(role);info=pd.DataFrame(d['rows'])
        keep=list(info.groupby('file').head(4).index) if role=='fit' else list(range(len(info)))
        norm=torch.tensor(probability([d['rows'][k] for k in keep]),device='cuda',dtype=torch.float64)
        records=[]
        for j in range(0,len(keep),4):
            idx=keep[j:j+4];q=d['refs']['direct'][idx];e=d['y'][idx]-q
            for name,v in candidates(d['x'][idx],q).items():
                val=torch.stack([e.square().mean((1,3,4)),v.square().mean((1,3,4)),(e*v).mean((1,3,4))],-1).cpu().numpy()
                for i,seq in zip(idx,val):
                    records.extend(dict(role=role,arm=name,**d['rows'][i],lead=t+1,base=b,power=p,dot=h) for t,(b,p,h) in enumerate(seq))
        frame=pd.DataFrame(records)
        if role=='fit':
            t=frame.groupby(['arm','file'])[['power','dot']].mean().groupby('arm').mean()
            coef=(t['dot']/t['power']).to_dict()
        frame['alpha']=frame.arm.map(coef)
        frame['mse']=frame.base+frame.alpha**2*frame.power-2*frame.alpha*frame['dot']
        rows.append(frame)
    d=pd.concat(rows);d.to_csv(ROOT/'ref_retrieval_probe_leads.csv.gz',index=False)
    g=d.groupby(['role','arm','file'])[['base','mse','alpha','dot','power']].mean().groupby(['role','arm']).mean()
    g.to_csv(ROOT/'ref_retrieval_probe.csv');print(g.to_string())
if __name__=='__main__':main()
