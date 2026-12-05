"""Train-only signed linear probes by spatial scale, evaluated on a common interior strip."""
import numpy as np
import torch
import pandas as pd
from common import load,ROLES,UNIT
from fit_state import device,probability
from scales import basis,partition,BANDS
from context_net import ROOT

ARMS=('forecast_only','ordered','absolute','sorted','upstream','downstream','opposite')
def features(z,e):
    n=len(z)
    hist=z[:,2:42].reshape_as(e)*UNIT
    current=z[:,42:82].reshape_as(e)*UNIT
    correction=z[:,82:].reshape_as(e)*UNIT
    last=torch.cat((hist[:,:,-1:],current[:,:,:-1]),2)
    shared=torch.stack((current,correction,current-last),3)[...,8:56]
    h=hist[:,:,[19,18,15,11]]
    def coeff(x):
        height,width=x.shape[-2:]
        return (basis(height,x.device)@x.double()@basis(width,x.device).T).flatten(-2)
    main=coeff(shared)
    alternatives={}
    for arm in ARMS[1:]:
        seq=h
        if arm=='opposite':seq=seq.flip(1)
        if arm=='sorted':seq=seq.sort(2).values
        if arm=='absolute':seq=seq.abs()
        left={'upstream':0,'downstream':16}.get(arm,8)
        alternatives[arm]=coeff(seq[...,left:left+48])
    return main,alternatives,coeff(e[...,8:56])

@torch.inference_mode()
def main():
    device()
    weights={}
    masks=partition(32,48,'cuda').flatten()
    output=[]
    for role in ROLES:
        data=load(role)
        prior=probability(data['rows'])
        for i in range(0,len(prior),12):
            ix=slice(i,i+12)
            z,e=(data[k][ix].cuda() for k in ('z','e'))
            common,aux,target=features(z,e)
            for j,band in enumerate(BANDS):
                mask=masks==j
                target_band=target[...,mask]
                for arm in ARMS:
                    x=common[...,mask]
                    if arm!='forecast_only':
                        h=aux[arm][...,mask].unsqueeze(2).expand(-1,-1,20,-1,-1)
                        x=torch.cat((x,h),3)
                    key=(band,arm)
                    if role=='fit':
                        w=torch.tensor(prior[ix],device='cuda')[:,None,None,None,None]
                        gram=((x@x.transpose(-1,-2))*w).sum(0)
                        cross=((x@target_band.unsqueeze(-1))*w).sum(0)
                        if key not in weights:weights[key]=[gram,cross]
                        else:
                            weights[key][0]+=gram
                            weights[key][1]+=cross
                    else:
                        pred=(weights[key].transpose(-1,-2)@x).squeeze(3)
                        def energy(a):return a.sum(-1).mean(1)/(32*48)
                        vals=torch.stack([energy(target_band.square()),energy(pred.square()),energy(pred*target_band)],-1).cpu().numpy()
                        for row,seq in zip(data['rows'][ix],vals):
                            output.extend(dict(split=role,**row,arm=arm,band=band,lead=t+1,base=b,power=p,dot=d,net=2*d-p)
                                          for t,(b,p,d) in enumerate(seq))
        if role=='fit':
            for key,(gram,cross) in weights.items():
                scale=gram.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-12)
                weights[key]=torch.linalg.solve(gram+.01*scale[...,None,None]*torch.eye(gram.size(-1),device='cuda'),cross)
            torch.save({k:v.cpu() for k,v in weights.items()},ROOT/'probe_weights.pt')
        print(role,flush=True)
    pd.DataFrame(output).to_csv(ROOT/'source_probe.csv.gz',index=False)
if __name__=='__main__':main()
