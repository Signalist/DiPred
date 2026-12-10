"""Source-selected point-estimator member count with predeclared noninferiority tolerance."""
import json
import time
import numpy as np
import pandas as pd
from budget_lib import HERE,torch,WidthVelocity,restored,draw
from budget_issue import BudgetIssue
from budget_scores import generator
from budget_summary import calc
from fit_state import device,load_split
from common import load
from law import Law

@torch.inference_mode()
def main():
    device()
    a=restored('correlated',72,'full',4800)
    b=WidthVelocity(72).cuda().eval()
    b.load_state_dict(torch.load(HERE/'budget_correlated_72_full_seed43_4800.pt',map_location='cuda')['weights'])
    law=Law('separable')
    results=[];pairs=[]
    source_k=None
    for role in ('source_selection','development','historical'):
        d=load(role)
        rows=[]
        for j in range(0,len(d['rows']),2):
            sl=slice(j,j+2)
            z,e=d['z'][sl].cuda(),d['e'][sl].cuda()
            s=law.scale(z)
            for rep in range(8):
                e0=law.sample(s,16,generator(619174+40*j+rep))
                for seed,m in [(42,a),(43,b)]:
                    vals=draw(m,z,s,torch.cat([e0,-e0]),4)
                    both=(vals[:16]+vals[16:])*.5
                    for k in ([2,4,8,16,32] if role=='source_selection' else sorted({source_k,32})):
                        err=(both[:k//2].mean(0)-e).square().flatten(1).mean(1)
                        rows.extend(dict(role=role,**meta,rep=rep,training=seed,k=k,mse=v) for meta,v in zip(d['rows'][sl],err.cpu().tolist()))
        t=pd.DataFrame(rows).groupby(['training','k','file']).mse.mean()
        results.extend(rows)
        interval={}
        for seed in [42,43]:
            for k in t.index.get_level_values(1).unique():
                score=calc(t.loc[seed,32],t.loc[seed,k])
                pairs.append(dict(role=role,training=seed,k=k,**score))
                interval[seed,k]=score['lo']
        if role=='source_selection':
            source_k=min(k for k in [2,4,8,16,32] if min(interval[42,k],interval[43,k])>-.5)
            (HERE/'budget_point_k_freeze.json').write_text(json.dumps(dict(k=source_k,rule='both source lower gain bounds > -0.5% vs paired K32'),indent=2)+'\n')
        print(role,source_k,flush=True)
    pd.DataFrame(results).to_csv(HERE/'budget_point_k_windows.csv.gz',index=False)
    pd.DataFrame(pairs).to_csv(HERE/'budget_point_k_pairs.csv',index=False)
    x=load_split('source_selection')['x'][:1].cuda()
    issue=BudgetIssue(42)
    g=np.random.default_rng(1892)
    times=[]
    for i in range(-3,30):
        for k in g.permutation(sorted(set((2,source_k,32)))):
            torch.cuda.synchronize()
            start=time.perf_counter()
            v,z=issue._prepare(x)
            s=issue.law.scale(z)
            noise=issue.law.sample(s,int(k)//2,generator(114))
            pred=v+draw(issue.net,z,s,torch.cat([noise,-noise]),4).mean(0)
            torch.cuda.synchronize()
            if i>=0:times.append(dict(rep=i,k=k,milliseconds=1000*(time.perf_counter()-start)))
    pd.DataFrame(times).to_csv(HERE/'budget_point_k_timing.csv',index=False)
if __name__=='__main__':main()
