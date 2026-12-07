"""Locked head evaluations; write all per-window scores, ensemble query values, and model state."""
import argparse
import hashlib
import os
import subprocess
import sys
import time
import pandas as pd
import torch
from registry import ROOT,CACHE,read,save,sha
from data import batches,verify_objects
from scores import point,probability,primary,queries,QUERIES
from models.routing import forecast
from risk import fit_law,members

def models(lock):
    result={}
    for k,v in lock['models'].items():
        file=ROOT/v['path']
        if sha(file)!=v['sha256']:raise ValueError(k)
        result[k]=torch.load(file,map_location='cpu')
    return result
def save_law(law,path):
    torch.save({k:[t.cpu() for t in v] if isinstance(v,list) else v.cpu() for k,v in law.items()},path)
def load_law(path):
    d=torch.load(path,map_location='cpu')
    return {k:[t.cuda() for t in v] if isinstance(v,list) else v.cuda() for k,v in d.items()}
@torch.inference_mode()
def run(roles):
    lock=read(ROOT/'candidate_lock.json')
    nets=models(lock)
    choice=lock['diagnostic_center']
    folder=ROOT/'runs'/'locked'
    folder.mkdir(exist_ok=True)
    out=CACHE/'risk_fit.pt'
    if not out.exists():
        law=fit_law(batches('fit'),lambda z:forecast(z,nets[choice]))
        save_law(law,out)
    else:law=load_law(out)
    record={'lock':sha(ROOT/'candidate_lock.json'),'law':sha(out),'fit_center':choice,'roles':{}}
    for role in roles:
        start=time.perf_counter()
        verify_objects([role])
        pt=[];scores=[];draws=[];routing=[]
        for z,w in batches(role):
            preds={k:v.cuda() for k,v in z['p'].items()}
            for k,model in nets.items():preds[k]=forecast(z,model)
            yy=z['y'].cuda()
            for k,p in preds.items():pt+=point(z['rows'],k,p,yy)
            for i,r in enumerate(z['rows']):
                x=z['x'][i:i+1].cuda()
                support=z['support'][i:i+1].cuda()
                y=yy[i:i+1]
                obs=support.square().mean((0,1,2,4,5,6))
                a,b=preds['history'][i],preds['ridge'][i]
                realized=(y-a).square().mean()-(y-b).square().mean()
                routing.append(dict(**r,observed_adv=float(obs[0]-obs[1]),future_adv=float(realized),
                    variance=float(x.var(2,unbiased=False).mean()),clock=r['rate']))
                sample=members(x,support,b[None],preds[choice][i:i+1],law,r)
                # Same fitted scale and correlation with the true source champion.
                sample['affine_sep']=members(x,support,preds['affine'][i:i+1],preds[choice][i:i+1],law,r)['ridge_sep']
                sample['native_iid32']=z['native_queries'][:,i:i+1].cuda()
                truth=queries(y)[0].cpu()
                for k,qs in sample.items():
                    scores+=probability([r],k,qs,y)
                    draws.append(dict(row=r,arm=k,truth=truth,values=qs[:,0].cpu()))
        pd.DataFrame(pt).to_csv(folder/(role+'_point.csv.gz'),index=False)
        pd.DataFrame(scores).to_csv(folder/(role+'_prob.csv.gz'),index=False)
        pd.DataFrame(routing).to_csv(folder/(role+'_skill.csv'),index=False)
        torch.save(draws,folder/(role+'_members.pt'))
        verify_objects([role])
        record['roles'][role]=dict(seconds=time.perf_counter()-start,windows=len(routing),summary=primary(pt))
        save(folder/'assessment.json',record)
        print(role,len(routing),record['roles'][role]['seconds'],flush=True)
if __name__=='__main__':run(sys.argv[1:])
