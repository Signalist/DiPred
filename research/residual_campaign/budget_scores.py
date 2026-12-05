"""File-paired diagnostics on the 15 source files and the six fixed query functionals."""
import argparse
import time
import numpy as np
import pandas as pd
from budget_lib import HERE,ROOT,restored,draw,torch
from common import load
from queries import query
from fit_state import device
from law import Law,pin
from scoring import empirical_crps

def generator(seed):
    return torch.Generator(device='cuda').manual_seed(seed)

def recouple(marginals,ranks):
    return marginals.sort(0).values.gather(0,ranks.argsort(0).argsort(0))

def affine(source,samples):
    return samples.mean(0)+(source-source.mean(0))*(samples.std(0)/source.std(0).clamp_min(1e-12))

class Record:
    def __init__(self):
        self.fields=[]
        self.queries=[]
        self.unit=torch.load(ROOT/'audit_scalar.pt',map_location='cuda')['query_unit']

    def add(self,meta,model,step,nfe,samples,e,seconds):
        t=query(e)
        q=query(samples)
        lo,hi=torch.quantile(q,q.new_tensor([.05,.95]),dim=0)
        y=empirical_crps(q,t)/self.unit
        vals=torch.stack([t,y,pin(t,hi),(hi-lo),((lo<=t)&(t<=hi)).float(),q.mean(0),lo,hi],-1).cpu().numpy()
        for row,seq in zip(meta,vals):
            for i,(truth,crps,p95,width,cov,mean,low,high) in enumerate(seq):
                self.queries.append(dict(**row,model=model,step=step,nfe=nfe,query=i+1,truth=truth,ncrps=crps,pin95=p95,
                                         width90=width,coverage90=cov,mean=mean,lo=low,hi=high))
        avg=samples.mean(0)
        lo,hi=torch.quantile(samples,samples.new_tensor([.05,.95]),dim=0)
        ms=(avg-e).square().mean((1,3,4))
        flat=lambda x:x.flatten(1).mean(1)
        vals=torch.stack([ms.mean(1),ms[:,0],ms[:,-5:].mean(1),flat(e.square()),flat(avg.square()),flat(e*avg),
                          flat(samples.var(0)),flat(empirical_crps(samples,e)),flat(pin(e,hi)),flat(hi-lo),
                          flat(((lo<=e)&(e<=hi)).float())],1).cpu().numpy()
        names=['point_mse','first_mse','last5_mse','direct_mse','mean_power','dot','member_variance','marginal_crps',
               'marginal_pin95','marginal_width90','marginal_coverage90']
        for r,values in zip(meta,vals):
            self.fields.append(dict(**r,model=model,step=step,nfe=nfe,members=len(samples),seconds_per_window=seconds/len(meta),
                                    **dict(zip(names,values))))

    def save(self,phase):
        pd.DataFrame(self.queries).to_csv(HERE/f'budget_queries_{phase}.csv.gz',index=False)
        pd.DataFrame(self.fields).to_csv(HERE/f'budget_fields_{phase}.csv.gz',index=False)

def run(phase):
    data=load('source_selection')
    z,e=data['z'].cuda(),data['e'].cuda()
    priors={arm:Law(prior) for arm,prior in [('correlated','separable'),('white','independent'),('joint','joint')]}
    scale=torch.cat([priors['correlated'].scale(v) for v in z.split(8)])
    if phase=='primary':
        specs=[(a,48,'full',s,n) for a in ['correlated','white'] for s in [2400,4800] for n in [1,2,4,8,16]]
        specs+=[('correlated',48,'null',2400,4)]
    else:
        specs=[('correlated',w,v,s,4) for w,v in [(32,'full'),(72,'full'),(48,'scale')] for s in [1200,2400,3600,4800]]
        specs+=[('correlated',48,'null',s,4) for s in (3600,4800)]
        specs+=[(a,48,'full',s,4) for a in ['correlated','white'] for s in (6000,7200)]
    nets={(arm,w,v,s):restored(arm,w,v,s) for arm,w,v,s,_ in specs}
    out=Record()
    for j in range(0,len(z),2):
        sl=slice(j,j+2)
        x,s,y,meta=z[sl],scale[sl],e[sl],data['rows'][sl]
        draws={a:p.sample(s,32,generator(15004+j)) for a,p in priors.items()}
        if phase=='primary':
            for a,val in draws.items():
                out.add(meta,a+'_prior',0,0,val,y,0.)
        saved={}
        for arm,w,v,step,nfe in specs:
            net=nets[arm,w,v,step]
            torch.cuda.synchronize()
            t=time.perf_counter()
            field=draw(net,x,s,draws[arm],nfe)
            torch.cuda.synchronize()
            cost=time.perf_counter()-t
            out.add(meta,f'{arm}_{w}_{v}',step,nfe,field,y,cost)
            if phase=='primary' and nfe==4 and v=='full' and step==2400:
                saved[arm]=field
        if phase=='primary':
            for arm in ('correlated','white'):
                a,b=draws[arm],saved[arm]
                for label,samples in [('prior_marg_flow_rank',recouple(a,b)),('flow_marg_prior_rank',recouple(b,a)),('affine',affine(a,b))]:
                    out.add(meta,arm+'_'+label,2400,4,samples,y,0.)
            out.add(meta,'white_marg_corr_rank',2400,4,recouple(saved['white'],saved['correlated']),y,0.)
            out.add(meta,'corr_marg_white_rank',2400,4,recouple(saved['correlated'],saved['white']),y,0.)
        if j%10==0:
            print(phase,j,flush=True)
    out.save(phase)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=['primary','train'])
    args=ap.parse_args()
    device()
    with torch.inference_mode():
        run(args.phase)
