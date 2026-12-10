import argparse
import json
import numpy as np
import pandas as pd
import torch
from fit_state import device,probability
from common import load,ROLES,UNIT
from context_net import ROOT,saved,predict
from evaluate import metrics
from scales import BANDS,energies

def subset(raw,role):
    if role!='fit':return list(range(len(raw['rows'])))
    table=pd.DataFrame(raw['rows'])
    return [int(group.index[i]) for _,group in table.groupby('file') for i in np.linspace(0,len(group)-1,4,dtype=int)]

def risk_reference():
    data=load('fit')
    weights=torch.tensor(probability(data['rows']),device='cuda',dtype=torch.float64)
    moments=torch.zeros((4,2,20),device='cuda',dtype=torch.float64)
    for i in range(0,len(weights),12):
        ix=slice(i,i+12)
        speed=data['z'][ix,2:42].cuda().reshape(-1,2,20,32,64).square().mean(2,keepdim=True).sqrt()*UNIT
        e=data['e'][ix].cuda().abs()
        for j,v in enumerate((speed,speed.square(),e,speed*e)):
            moments[j]+=(v.double().mean((-1,-2))*weights[ix,None,None]).sum(0)
    x,xx,y,xy=moments
    slope=(xy-x*y)/(xx-x.square()).clamp_min(1e-16)
    return [a[None,:,:,None,None].float() for a in (y,y-slope*x,slope)]

def score():
    device()
    models={}
    tasks=['mean','extended','nonzero','last','anchor','raw','risk','oof','infit']
    for task in tasks:
        for p in ROOT.glob(task+'_*.pt'):
            a,s=p.stem[len(task)+1:].rsplit('_',1)
            models[task,a,int(s)]=saved(task,a,int(s))
    prior,intercept,slope=risk_reference()
    frames,windows,bands,risk=[],[],[],[]
    for role in ROLES:
        raw=load(role)
        ids=subset(raw,role)
        for i in range(0,len(ids),8):
            ix=ids[i:i+8]
            rows=[raw['rows'][j] for j in ix]
            z,e,v=(raw[k][ix].cuda() for k in ('z','e','base'))
            correction=UNIT*z[:,82:].reshape_as(e)
            y=v+e
            abs_e=e.abs()
            h=z[:,2:42].reshape_as(e)
            amp=h.square().mean(2,keepdim=True).sqrt()*UNIT
            risk_fields={'train_prior':prior.expand_as(e),'local_rms':(intercept+slope*amp).clamp_min(0)}
            outputs={}
            for (task,arm,seed),net in models.items():
                d=predict(net,z,task)
                if task=='risk':
                    risk_fields[arm]=d
                else:
                    outputs[task,arm,seed]=d
            for arm,d in risk_fields.items():
                mse=(d-abs_e).square().mean((1,3,4))
                dc=d-d.mean((1,3,4),keepdim=True)
                ec=abs_e-abs_e.mean((1,3,4),keepdim=True)
                corr=(dc*ec).mean((1,3,4))/(dc.square().mean((1,3,4))*ec.square().mean((1,3,4))).sqrt().clamp_min(1e-15)
                for row,seq,cc in zip(rows,mse.cpu().numpy(),corr.cpu().numpy()):
                    risk.extend(dict(split=role,arm=arm,**row,lead=k+1,magnitude_mse=m,spatial_corr=c) for k,(m,c) in enumerate(zip(seq,cc)))
            for (task,arm,seed),d in outputs.items():
                base=v-correction if task=='raw' else v
                err=e+correction if task=='raw' else e
                tag=dict(split=role,task=task,arm=arm,seed=seed)
                met,lead=metrics(base+d,y,base)
                met.update(first12=lead[:,:12].mean(1),last8=lead[:,12:].mean(1))
                arr=torch.stack(list(met.values()),1).cpu().numpy()
                windows.extend(dict(**tag,**r,**dict(zip(met,val))) for r,val in zip(rows,arr))
                avg=lambda a:a.mean((1,3,4))
                vals=torch.stack((lead,avg(err.square()),avg(d.square()),avg(err*d)),2).cpu().numpy()
                for r,seq in zip(rows,vals):
                    frames.extend(dict(**tag,**r,lead=t+1,mse=m,base=p,power=q,dot=c) for t,(m,p,q,c) in enumerate(seq))
                if task not in ('mean','raw','nonzero','anchor'):continue
                surrounds=[('full',err,d),('crop4',err[...,4:-4,4:-4],d[...,4:-4,4:-4])]
                if arm=='G' and task in ('mean','raw','nonzero'):
                    local=outputs[task,'Lwide',seed]
                    surrounds.append(('add_to_Lwide',err-local,d-local))
                for region,src,inc in surrounds:
                    val=energies(src,inc).cpu().numpy()
                    for row,series in zip(rows,val):
                        for k,vec in enumerate(series):
                            bands.extend(dict(**tag,**row,region=region,lead=k+1,band=b,base=m,power=p,dot=c,net=2*c-p) for b,(m,p,c) in zip(BANDS,vec))
        print(role,len(ids),flush=True)
    for name,items in [('windows',windows),('frames',frames),('bands',bands),('risk',risk)]:
        pd.DataFrame(items).to_csv(ROOT/(name+'.csv.gz'),index=False)
if __name__=='__main__':
    with torch.inference_mode():score()
