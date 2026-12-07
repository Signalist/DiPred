"""Post-scoring decomposition of deployed finite empirical CDFs; no optimization."""
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from registry import ROOT,read,sha,save
from scores import QUERIES
from risk import lift
from data import batches

def main():
    out=ROOT/'runs/locked'
    rows=[]
    for role in ('validation','outer','fresh','old_panel'):
        raw=torch.load(out/(role+'_members.pt'),map_location='cpu')
        groups=defaultdict(dict)
        key=lambda r:(r['domain'],r['file'],r['rate'],r['origin'])
        for a in raw:groups[key(a['row'])][a['arm']]=a
        for z,_ in batches(role):
            for i,r in enumerate(z['rows']):
                pair=groups[key(r)]
                a,b=[pair[k]['values'].double() for k in ('center_sep','direct_task')]
                mu_a,mu_b=a.mean(0),b.mean(0)
                sd_a,sd_b=[torch.std(t,0,unbiased=False) for t in (a,b)]
                assert (sd_a>0).all()
                fields=[a,a-mu_a+mu_b,(a-mu_a)/sd_a*sd_b+mu_b,b]
                for n,v in zip(('separable','replace_location','replace_location_scale','direct'),fields):
                    # All six outputs of each transformed member have a common full-field realization.
                    lift(z['p']['affine'][i:i+1].double(),v[:,None])
                    y=pair['center_sep']['truth']
                    crps=(v-y).abs().mean(0)-.5*(v[:,None]-v[None]).abs().mean((0,1))
                    for q,c in zip(QUERIES,crps):
                        rows.append(dict(role=role,**r,query=q,stage=n,crps=c.item()))
    d=pd.DataFrame(rows)
    d.to_csv(out/'posthoc_query_swaps.csv.gz',index=False)
    f=d.groupby(['role','domain','file','query','stage']).crps.mean().groupby(['role','domain','query','stage']).mean().unstack()
    f['location_reduction']=f.separable-f.replace_location
    f['scale_reduction']=f.replace_location-f.replace_location_scale
    f['shape_reduction']=f.replace_location_scale-f.direct
    f.to_csv(ROOT/'tables/posthoc_components.csv')
    save(out/'posthoc.json',dict(protocol=sha(ROOT/'QUERY_ATTRIBUTION.md'),rows=len(d),metric='empirical CDF CRPS',source='stored K32 members'))
if __name__=='__main__':
    torch.set_num_threads(2)
    main()
