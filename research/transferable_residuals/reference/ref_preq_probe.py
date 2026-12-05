"""A measured error state available online from eight past observations predicting the next twelve past frames."""
import pandas as pd
import torch
from torch.nn import functional as F
from ref_train import dataset
from ref_model import ROOT,UNIT
from fit_state import device,probability
from wave_model import restore
@torch.no_grad()
def short_fields(wave,x):
    earlier=wave(x[:,:,:8])
    observed=x[:,:,8:]-earlier
    w=wave(x[:,:,-8:])
    continuation=wave(w[:,:,-8:])[:,:,:8]
    return torch.cat((w,continuation),2),observed

def site(a):return a.flatten(1,2) if a.ndim==5 else a
def design(x,q,w,s):
    m=x.mean(2,keepdim=True)
    base=torch.cat([m[:,:,0]/.1,site((x-m)/UNIT),site((q-m)/UNIT),site((w-q)/UNIT)],1)
    return {'physical':base,'observed_proxy_error':torch.cat([base,site(s/UNIT)],1)}
@torch.inference_mode()
def main():
    device();wave=restore('prefix','local',42).eval()
    coefs={};rows=[]
    for role in ('fit','source_selection'):
        d=dataset(role);ids=d['rows'];p=torch.tensor(probability(ids),dtype=torch.float64,device='cuda')
        covs={k:0 for k in ('physical','observed_proxy_error')}
        for j in range(0,len(ids),8):
            sl=slice(j,j+8);x,q,y=(d['x'][sl],d['refs']['direct'][sl],d['y'][sl])
            w,s=short_fields(wave,x);target=site((y-q)/UNIT).permute(0,2,3,1).reshape(len(x),-1,40).double()
            for k,a in design(x,q,w,s).items():
                a=a.permute(0,2,3,1).reshape(len(x),-1,a.shape[1]).double()
                a=torch.cat((a,torch.ones_like(a[:,:,:1])),2)
                if role=='fit':
                    z=torch.cat((a,target),2)
                    covs[k]=covs[k]+((z.transpose(1,2)@z/z.shape[1])*p[sl,None,None]).sum(0)
                else:
                    pred=(a@coefs[k]-target).reshape(len(x),32,64,2,20).square().mean((1,2,3))*UNIT**2
                    for r,c in zip(ids[sl],pred.cpu().numpy()):
                        rows.append(dict(**r,arm=k,mse=c.mean(),first=c[0],early=c[:5].mean(),late=c[-5:].mean()))
        if role=='fit':
            for k,g in covs.items():
                n=len(g)-40;a=g[:n,:n];b=g[:n,n:]
                sd=a.diag().clamp_min(1e-8).sqrt()
                coefs[k]=torch.linalg.solve(a/sd[:,None]/sd[None,:]+.01*torch.eye(n,device=g.device,dtype=g.dtype),b/sd[:,None])/sd[:,None]
    f=pd.DataFrame(rows);f.to_csv(ROOT/'ref_preq_probe_windows.csv',index=False)
    g=f.groupby(['arm','file'])[['mse','first','early','late']].mean().groupby('arm').mean()
    g.to_csv(ROOT/'ref_preq_probe.csv');print(g*1e6)
if __name__=='__main__':main()
