"""Preserve complete voxel marginals or member ranks using the same forecast field ensemble."""
import numpy as np
import pandas as pd
import torch
from common import load
from fit_state import device
from law import pin
from coupled_model import ROOT, MixedPrior, load_generator
from coupled_score_fit import fair_crps
from queries import ROOT as OLD, query
from scoring import empirical_crps


@torch.inference_mode()
def run():
    device()
    prior=MixedPrior()
    unit=torch.load(OLD/'audit_scalar.pt',map_location='cuda')['query_unit']
    nets={a:load_generator(a,42) for a in ['haarscore','pixelscore']}
    out=[]
    for role in ['source_selection','development','historical']:
        data=load(role)
        for j in range(0,len(data['rows']),2):
            sl=slice(j,j+2)
            z,e=[data[k][sl].cuda() for k in ('z','e')]
            s=prior.law.scale(z)
            y=query(e)
            for rep in range(3):
                rng=torch.Generator(device='cuda').manual_seed(8906+1000*rep+j)
                ez=prior.sample(s,32,rng)
                sep=prior.law.sample(s,32,torch.Generator(device='cuda').manual_seed(8906+1000*rep+j))
                def record(method,field):
                    q=query(field)
                    crps=empirical_crps(q,y)/unit
                    fair=fair_crps(q,y)/unit
                    lo,hi=torch.quantile(q,q.new_tensor([.05,.95]),dim=0)
                    vals=torch.stack((crps,fair,pin(y,hi),((y>=lo)&(y<=hi)).float(),hi-lo,q.mean(0),q.std(0)),dim=-1).tolist()
                    for meta,vs in zip(data['rows'][sl],vals):
                        out.extend(dict(split=role,**meta,rep=rep,arm=method,query=k+1,ncrps=a,nfair=b,pin95=p,
                                        coverage90=c,width90=w,mean=m,std=sd) for k,(a,b,p,c,w,m,sd) in enumerate(vs))
                record('mixed',ez)
                record('separable',sep)
                fields={arm:net.sample(z,s,ez) for arm,net in nets.items()}
                for arm,d in fields.items():
                    record(arm,d)
                # Use the same member set at every voxel in all counterfactuals.
                proposed=fields['haarscore']
                ranked=proposed.argsort(0).argsort(0)
                for arm,ref in [('mixed',ez),('pixelscore',fields['pixelscore'])]:
                    record('haar_margins_'+arm+'_ranks',proposed.sort(0).values.gather(0,ref.argsort(0).argsort(0)))
                    record(arm+'_margins_haar_ranks',ref.sort(0).values.gather(0,ranked))
        print(role,flush=True)
    d=pd.DataFrame(out)
    d.to_csv(ROOT/'coupled_rank_windows.csv.gz',index=False)
    cols=['ncrps','nfair','pin95','coverage90','width90','mean','std']
    d.groupby(['split','arm','file','query'])[cols].mean().groupby(['split','arm','query']).mean().to_csv(ROOT/'coupled_rank_queries.csv')
    views=[]
    for group,where in [('all',d['query']>0),('transfer',d['query']>3),('peak',d['query']==6)]:
        t=d[where].groupby(['split','arm','file'])[cols].mean().groupby(['split','arm']).mean().reset_index()
        t['subset']=group
        views.append(t)
    pd.concat(views).to_csv(ROOT/'coupled_rank_summary.csv',index=False)


if __name__=='__main__':run()
