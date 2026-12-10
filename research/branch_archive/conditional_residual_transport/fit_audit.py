"""Fit split only. Check second moment decomposition before correlation shrinkage."""
import time
import numpy as np
import pandas as pd
import torch
from queries import ROOT,query,proxy
from common import load
from fit_state import probability,device
from law import Law,matrix,corr

def factors(a):
    blocks={'cy':matrix(a),'tx':matrix(a).transpose(1,2)}
    blocks.update({key:a.movedim(i+1,1).reshape(len(a),a.shape[i+1],-1) for i,key in enumerate('ctyx')})
    return {key:(v@v.transpose(1,2)).mean(0)/v.shape[-1] for key,v in blocks.items()}

@torch.inference_mode()
def main():
    device()
    start=time.perf_counter()
    d=load('fit')
    law=Law('separable')
    z,e=d['z'].cuda(),d['e'].cuda()
    s=torch.cat([law.scale(b) for b in z.split(10)])
    a=(e/s).double()
    p=torch.as_tensor(probability(d['rows']),device='cuda')
    mu=(a*p[:,None,None,None,None]).sum(0,keepdim=True)
    means=factors(mu)
    centered,raw={},{}
    groups=pd.DataFrame(d['rows']).groupby('file')
    for _,g in groups:
        for dest,part in [(raw,a[g.index]),(centered,a[g.index]-mu)]:
            for key,val in factors(part).items():dest[key]=dest.get(key,0)+val/len(groups)
    records=[]
    for key in raw:
        total,shared,noise=raw[key],means[key],centered[key]
        err=(total-shared-noise).abs().max().item()
        assert err<1e-10
        fit_delta=(corr(total).float()-law.params[key]).abs().max().item()
        assert fit_delta<.002
        records.append(dict(axis=key,raw_trace=total.trace().item(),mean_fraction=(shared.trace()/total.trace()).item(),max_identity_error=err,prior_replay=fit_delta,
                         centered_corr_fro_rel=((corr(noise)-corr(total)).norm()/corr(total).norm()).item()))
    params={k:corr(v).float().cpu() for k,v in centered.items()}
    q=query(e)
    q_scale=proxy(s)
    normalized=q/q_scale
    # Each original file has equal mass. Each scalar distribution has its own CDF.
    values,order=normalized.sort(0)
    cumulative=p[order].cumsum(0)
    work=dict(centered=params,mean=mu.float().cpu(),query_unit=(p@q.double().abs()).float().cpu(),
              scalar_values=values.cpu(),scalar_cdf=cumulative.cpu(),scalar_sd=(p@normalized.double().square()).sqrt().float().cpu())
    torch.save(work,ROOT/'audit_scalar.pt')
    pd.DataFrame(records).assign(seconds=time.perf_counter()-start).to_csv(ROOT/'moment_audit.csv',index=False)
if __name__=='__main__':main()
