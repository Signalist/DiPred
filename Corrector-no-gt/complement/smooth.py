"""Choose an inexpensive transition on source development, then diagnose historical data."""
import json
import numpy as np
import pandas as pd
import torch
from conditional_rollout.data import array, dataset, OUT as PRIOR
from conditional_rollout.adapt import Plan
from conditional_rollout.source import tensors
from long_piv import backbone
from reliability.backbone import configure
from .data import OUT, WEIGHTS, SEEDS, save
from .handoff import PERIODS
# Weight is zero for 'prefix' calls, then rises by equal increments for 'mixed' calls.
GRID=[(prefix,mixed) for prefix in range(0,5) for mixed in (0,1,2,3,4)]
def blend_step(b,r,weight):
    return b+(r-b)*weight

@torch.inference_mode()
def errors(rows, net, source, candidates):
    x=array(rows,'x')
    y=array(rows,'y')
    r=Plan(x,source,1200,None,['ordered']).paths['ordered']
    reference_mse=(r-y).square().mean((1,3,4)).cpu().numpy()
    state=torch.stack([x]*len(candidates))
    costs=np.broadcast_to(reference_mse,(len(candidates),)+reference_mse.shape).copy()
    for j in range(max(p+m for p,m in candidates)):
        live=[i for i,(p,m) in enumerate(candidates) if j<p+m]
        h=state[live].flatten(0,1)
        pred=torch.cat([net(v.contiguous()) for v in h.split(40)]).reshape(len(live),*x.shape)
        weight=x.new_tensor([max(0,(j-p+1)/(m+1)) for p,m in (candidates[i] for i in live)])
        sli=slice(20*j,20*j+20)
        pred=blend_step(pred,r[None,:,:,sli],weight[:,None,None,None,None,None])
        state[live]=pred
        costs[live,:,sli]=(pred-y[None,:,:,sli]).square().mean((2,4,5)).cpu().numpy()
    return costs

def run(role,grid):
    rows=dataset(role)
    scores=[]
    source=tensors()
    for seed in SEEDS:
        net=backbone.load('cylinder',seed)
        for i in range(0,len(rows),6):
            part=rows[i:i+6]
            costs=errors(part,net,source,grid)
            for (p,m),values in zip(grid,costs):
                for lo,hi in PERIODS:
                    for r,v in zip(part,values[:,lo:hi].mean(1,dtype=np.float64)):
                        scores.append((role,seed,r['re'],r['file'],r['start'],p,m,lo+1,hi,v))
    return pd.DataFrame(scores,columns=['role','seed','re','file','origin','prefix','mixed','first','last','mse'])

def main():
    configure()
    dev=run('dev',GRID)
    means=dev.groupby(['prefix','mixed','first','last','re']).mse.mean().groupby(level=['prefix','mixed','first','last']).mean().unstack(['first','last'])
    obj=(means[1,200]+means[161,200])/2
    grid=sorted(GRID,key=lambda k:(obj[k],sum(k),k))
    best=next(k for k in grid if k[1]>0)
    hard=next(k for k in grid if k[1]==0)
    save(WEIGHTS/'station_handoff.json',dict(hard=list(hard),smooth=list(best),first_choice=list(grid[0]),training='historical 12 source dev Re'))
    print('source best smooth and hard',best,hard,flush=True)
    dev.groupby(['prefix','mixed','first','last']).mse.mean().to_csv(OUT/'smooth_source_grid.csv')
    hist=run('new_cylinder',[best,hard])
    hist.to_csv(OUT/'smooth_historical_by_trajectory.csv.gz',index=False)
    archived=pd.read_csv(OUT/'historical_handoff_by_trajectory.csv.gz').query("cohort=='historical26'").groupby(['arm','first','last','re']).mse.mean()
    current=hist.groupby(['prefix','mixed','first','last','re']).mse.mean()
    np.testing.assert_allclose(current.loc[hard].to_numpy(),archived.loc['hard'].to_numpy(),rtol=6e-5)
    results=[]
    for lo0,hi in PERIODS:
        lo=lo0+1
        g=current.loc[best+(lo,hi)]
        for alt in ('native','hard','adapt_alone','adaptblend','openfit'):
            base=archived.loc[(alt,lo,hi)]
            np.testing.assert_array_equal(base.index,g.index)
            ids=np.random.default_rng(42001).integers(len(g),size=(8000,len(g)))
            eff=100*(1-g.to_numpy()[ids].mean(1)/base.to_numpy()[ids].mean(1))
            results.append((lo,hi,alt,100*(1-g.mean()/base.mean()),*np.quantile(eff,[.0125,.9875]),int((g<base).sum())))
    res=pd.DataFrame(results,columns=['first','last','denominator','smooth_gain','low','high','wins'])
    res.to_csv(OUT/'smooth_historical.csv',index=False)
    print(res.query('last==200').round(3).to_string(index=False),flush=True)

if __name__=='__main__':
    main()
