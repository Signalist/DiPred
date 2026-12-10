"""Frozen checkpoints. Reassess finite-member uncertainty; no retraining or selection."""
import math
import pandas as pd
import torch
from common import load
from fit_state import device,load_split
from state_data import Native
from law import Law,pin
from queries import ROOT,query,proxy
from scoring import empirical_crps
from transport import load_flow,draw

def qscore(rows,meta,arm,rep,truth,samples,units):
    n=len(samples)
    a=(samples-truth).abs().mean(0)
    emp=empirical_crps(samples,truth)
    fair=emp-(a-emp)/(n-1)
    lo,hi=torch.quantile(samples,samples.new_tensor([.05,.95]),dim=0)
    vals=torch.stack((emp,fair,emp/units,fair/units,pin(truth,hi),hi-lo,((lo<=truth)&(truth<=hi)).float()),-1).cpu().numpy()
    for r,seq in zip(meta,vals):
        rows.extend(dict(**r,arm=arm,rep=rep,query=i+1,crps=c,fair_crps=f,norm_crps=n1,norm_fair=n2,pin95=p,width90=w,cov90=cv)
                    for i,(c,f,n1,n2,p,w,cv) in enumerate(seq))

def multivariate(rows,meta,arm,draws,e,std):
    n=len(draws)
    flat=draws.flatten(2).transpose(0,1).contiguous()
    energy=torch.cdist(flat,flat).mean((1,2))/math.sqrt(flat.shape[-1])
    score=(draws-e).square().flatten(2).mean(2).sqrt().mean(0)-.5*energy
    hi=torch.quantile(draws,.95,dim=0)
    loss=pin(e,hi)/std
    hits=(e<=hi).float()
    vals=torch.stack([loss.mean((2,3,4)),hits.mean((2,3,4))],-1).cpu().numpy()
    for r,es,series in zip(meta,score.tolist(),vals):
        rows.extend(dict(**r,arm=arm,channel=c,energy_score=es,std_pin95=p,hit95=h) for c,(p,h) in enumerate(series))

@torch.inference_mode()
def main():
    device()
    laws={k:Law(k) for k in ['independent','separable','joint']}
    nets={k:load_flow(k) for k in ['white','correlated']}
    stats=torch.load(ROOT/'audit_scalar.pt',map_location='cuda')
    cdf=stats['scalar_cdf'].T.contiguous()
    native=Native()
    out,fields=[],[]
    for role in ['source_selection','development','historical']:
        d=load(role)
        raw=load_split(role)
        for j in range(0,len(d['rows']),2):
            ix=slice(j,j+2)
            meta=[dict(split=role,**r) for r in d['rows'][ix]]
            z,e,v=(d[k][ix].cuda() for k in ['z','e','base'])
            scale=laws['separable'].scale(z)
            target=query(e)
            for rep,seed in enumerate([15004,71505,109506]):
                def rng():
                    return torch.Generator(device='cuda').manual_seed(seed+j)
                for arm in ['independent','separable','joint','white','correlated','scalar_empirical','native']:
                    if arm=='scalar_empirical':
                        uniform=torch.rand((6,32*len(z)),device='cuda',generator=rng()).double()
                        index=torch.searchsorted(cdf,uniform).clamp_max(cdf.shape[1]-1)
                        samples=stats['scalar_values'].T.gather(1,index).T.reshape(32,len(z),6)*proxy(scale)
                    else:
                        if arm=='native':
                            x=raw['x'][ix].cuda()
                            h=(x-native.mean)/native.std
                            seed0=200000+4*j+rep*100000
                            members=[(native.net.rollout(h.repeat(8,1,1,1,1),seed=seed0+i,sign=1)*native.std+native.mean).reshape(8,*x.shape)-v for i in range(4)]
                            samples=torch.cat(members)
                        else:
                            prior=laws[{'white':'independent','correlated':'separable'}.get(arm,arm)]
                            # Same request size as the primary score before taking its first 32.
                            samples=prior.sample(scale,64,rng())[:32]
                            if arm in nets:
                                samples=torch.cat([draw(nets[arm],z,scale,b,4) for b in samples.split(4)])
                        if rep==0:multivariate(fields,meta,arm,samples,e,native.std)
                        samples=query(samples)
                    qscore(out,meta,arm,rep,target,samples,stats['query_unit'])
        print(role,flush=True)
    pd.DataFrame(out).to_csv(ROOT/'member_repeats.csv.gz',index=False)
    pd.DataFrame(fields).to_csv(ROOT/'multivariate_windows.csv.gz',index=False)
if __name__=='__main__':main()
