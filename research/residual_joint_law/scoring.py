import math
import numpy as np
import pandas as pd
import torch
from law import Law,ROOT,patch,gaussian,pin,SHIFTS,paired_slices
from common import load
from fit_state import device

def batchmean(x):
    return x.flatten(1).mean(1)

def record(out,meta,metrics):
    tab=pd.DataFrame({k:v.detach().cpu().numpy() for k,v in metrics.items()})
    out.extend(dict(**r,**s) for r,s in zip(meta,tab.to_dict('records')))

def gaussian_metrics(e,s,regional):
    t=patch(e).mean((1,2,3))
    q=1.6448536269514722
    return dict(reg_crps=gaussian(t,regional),reg_pin95=pin(t,q*regional),reg_hit95=(t<=q*regional).float(),reg_cov90=(t.abs()<=q*regional).float(),
                reg_width90=2*q*regional,reg_target=t,reg_scale=regional,marg_crps=batchmean(gaussian(e,s)),pin95=batchmean(pin(e,q*s)),cov90=batchmean((e.abs()<=q*s).float()),
                width90=2*q*batchmean(s),point_mse=batchmean(e.square()),member_mse=batchmean(e.square()+s.square()))

def empirical_crps(samples,target):
    ordered=samples.sort(0).values
    n=len(samples)
    ranks=(2*torch.arange(1,n+1,device=target.device)-n-1).reshape((n,)+(1,)*target.ndim)
    return (samples-target).abs().mean(0)-(ordered*ranks).mean(0)/n

def empirical_metrics(draws,e,full=True):
    rt=patch(e).mean((-1,-2,-3))
    pred=patch(draws).mean((-1,-2,-3))
    lo,hi=torch.quantile(pred,pred.new_tensor([.05,.95]),dim=0)
    val=dict(reg_crps=empirical_crps(pred,rt),reg_pin95=pin(rt,hi),reg_cov90=((lo<=rt)&(rt<=hi)).float(),reg_width90=hi-lo,
             reg_hit95=(rt<=hi).float(),reg_q95=hi,point_mse=batchmean((draws.mean(0)-e).square()),member_mse=batchmean((draws-e).square().mean(0)))
    if full:
        lo,hi=torch.quantile(draws,draws.new_tensor([.05,.95]),dim=0)
        val.update(marg_crps=batchmean(empirical_crps(draws,e)),pin95=batchmean(pin(e,hi)),cov90=batchmean(((lo<=e)&(e<=hi)).float()),width90=batchmean(hi-lo))
        for label,d in SHIFTS.items():
            i,j=paired_slices(d)
            moment=(draws[(...,)+i]-draws[(...,)+j]).abs().mean(0)
            val['vs_'+label]=batchmean(((e[(...,)+i]-e[(...,)+j]).abs()-moment).square())
    return val

def score_laws():
    device()
    scores,mc=[],[]
    for role in ['source_selection','development','historical']:
        data=load(role)
        for fold in ['all','omit0','omit1','omit2']:
            for arm in ['independent','separable','joint']:
                law=Law(arm,fold)
                for k in range(0,len(data['rows']),4):
                    z,e=[data[key][k:k+4].cuda() for key in ('z','e')]
                    s=law.scale(z)
                    meta=[dict(**r,split=role,refit=fold,arm=arm) for r in data['rows'][k:k+4]]
                    ss=law.region_std(s)
                    vals=gaussian_metrics(e,s,ss)
                    for label,d in SHIFTS.items():
                        i,j=paired_slices(d)
                        s1,s2=s[(...,)+i],s[(...,)+j]
                        spread=(s1.square()+s2.square()-2*law.rhos[label]*s1*s2).clamp_min(0).sqrt()
                        vals['vs_'+label]=batchmean(((e[(...,)+i]-e[(...,)+j]).abs()-math.sqrt(2/math.pi)*spread).square())
                    record(scores,meta,vals)
                    if arm=='independent':
                        std=patch(s).square().mean((1,2,3)).sqrt()*law.params['regional']
                        record(scores,[dict(r,arm='regional_scalar') for r in meta],{k:v for k,v in gaussian_metrics(e,s,std).items() if k.startswith('reg_')})
                    if fold=='all':
                        rng=torch.Generator(device='cuda').manual_seed(1205+k)
                        draws=law.sample(s,128,rng)
                        for n in [8,32,128]:
                            record(mc,[dict(r,members=n) for r in meta],empirical_metrics(draws[:n],e,False))
                        if role=='source_selection' and k==0 and arm=='joint':
                            np.savez_compressed(ROOT/'case.npz',truth=e[0].cpu().numpy(),sigma=s[0].cpu().numpy(),sample=draws[0,0].cpu().numpy(),regional_samples=patch(draws[:,0]).mean((1,2,3)).cpu().numpy())
    pd.DataFrame(scores).to_csv(ROOT/'gaussian_windows.csv.gz',index=False)
    pd.DataFrame(mc).to_csv(ROOT/'member_windows.csv.gz',index=False)
if __name__=='__main__':
    with torch.inference_mode():score_laws()
