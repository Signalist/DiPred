"""Resolve mean and centered direction and energy by physical lead, channel and spatial quadrant."""
import numpy as np
import pandas as pd
from .core import Engine, OUT, SEEDS, configure, load_net_fit, torch
from .data import measured
from .score import TRAINED, issue

@torch.no_grad()
def main():
    configure()
    output=[]
    for role in ('fit','selection','historical22','locked12'):
        h,y,_=measured(role,200)
        for seed in SEEDS:
            e=Engine(seed)
            pairs=[('mean318','simple'),('split','free_fresh'),('strong_split','strong_free')]
            if seed==42: pairs.append(('corr','mean318'))
            nets={k:load_net_fit(k,seed) for pair in pairs for k in pair if k in TRAINED}
            for method,reference in pairs:
                total=None
                for s in range(0,len(h),6):
                    x=h[s:s+6].cuda()
                    p,_=issue(e,x,10,method,nets)
                    q,_=issue(e,x,10,reference,nets)
                    d=p.double()-q.double()
                    r=y[s:s+6].cuda().double()-q.double()
                    rm=r.mean(3,keepdim=True);dm=d.mean(3,keepdim=True)
                    rc=r-rm;dc=d-dm
                    terms=(2*r*d,d*d,2*rm*dm,dm*dm,2*rc*dc,dc*dc)
                    def reduce(field):
                        n,b,c,t,rows,cols=field.shape
                        a=field.reshape(n,b,c,t,2,rows//2,2,cols//2).mean((5,7)).sum(0)
                        return a.expand(b,c,20,2,2)
                    chunk=torch.stack([reduce(v) for v in terms],-1)
                    total=chunk if total is None else total+chunk
                vals=(total/len(h)).cpu().numpy().transpose(1,0,2,3,4,5).reshape(-1,6)
                ix=pd.MultiIndex.from_product([('u','v'),range(1,201),range(2),range(2)],names=['channel','lead','row_half','col_half'])
                output.append(pd.DataFrame(vals,index=ix,columns=['A','Q','A_mean','Q_mean','A_dyn','Q_dyn']).reset_index().assign(role=role,seed=seed,model=method,reference=reference))
                print(role,seed,method,flush=True)
    pd.concat(output).to_csv(OUT/'direction-by-lead-region.csv.gz',index=False,float_format='%.9g')

def verify():
    v=pd.read_csv(OUT/'direction-by-lead-region.csv.gz')
    keys=['role','seed','model','reference']
    assert not v.duplicated(keys+['channel','lead','row_half','col_half']).any()
    g=v.groupby(keys)
    assert len(g)==40 and g.size().eq(2*200*4).all()
    scores=pd.read_csv(OUT/'seed-scores.csv').query("period=='full200'").set_index(['role','seed','model'])
    results=[]
    for (role,seed,model,reference),z in g.mean(numeric_only=True).iterrows():
        baseline=scores.loc[role,seed,reference];model_score=scores.loc[role,seed,model]
        rec=dict(role=role,seed=seed,model=model,reference=reference)
        for key,col in [('mse',''),('mean','_mean'),('dyn','_dyn')]:
            net=z['A'+col]-z['Q'+col]
            rec[key]=abs(net-(baseline[key]-model_score[key]))
            assert rec[key]<2e-9,(rec,key)
        results.append(rec)
    pd.DataFrame(results).to_csv(OUT/'direction-audit.csv',index=False)

if __name__=='__main__':
    import sys
    verify() if 'verify' in sys.argv else main()
