"""Within the same issued ensemble, exchange finite marginals, ranks, mean or scale."""
import json
import pandas as pd
from budget_lib import HERE,draw,restored,torch
from budget_scores import generator,affine,recouple,Record
from budget_summary import calc
from common import load
from fit_state import device
from law import Law

@torch.inference_mode()
def main():
    device()
    chosen=json.loads((HERE/'budget_freeze.json').read_text())['width']
    d=load('source_selection')
    z,e=d['z'].cuda(),d['e'].cuda()
    models=[('correlated',chosen,4800),('correlated',48,2400),('white',48,2400),('white',48,4800)]
    priors={a:Law(p) for a,p in [('correlated','separable'),('white','independent')]}
    nets={(a,w,j):restored(a,w,'full',j) for a,w,j in models}
    out=Record()
    for j in range(0,len(z),2):
        sl=slice(j,j+2)
        x,y,meta=z[sl],e[sl],d['rows'][sl]
        s=priors['correlated'].scale(x)
        for a,w,step in models:
            prior=priors[a].sample(s,32,generator(15004+j))
            post=draw(nets[a,w,step],x,s,prior,4)
            pm,gm=prior.mean(0),post.mean(0)
            sc=post.std(0)/prior.std(0).clamp_min(1e-12)
            controls={'prior':prior,'flow':post,'prior_marg_flow_rank':recouple(prior,post),
                      'flow_marg_prior_rank':recouple(post,prior),'mu_only':prior+gm-pm,
                      'sd_only':pm+(prior-pm)*sc,'affine':affine(prior,post)}
            for name,f in controls.items():
                out.add(meta,f'{a}_{w}_{name}',step,4,f,y,0.)
    q=pd.DataFrame(out.queries)
    q.to_csv(HERE/'budget_mechanism_queries.csv.gz',index=False)
    rows=[]
    for tag,inds in [('selection',[1,2,3]),('peak',[6]),('all',[1,2,3,4,5,6])]:
        t=q[q['query'].isin(inds)].groupby(['model','step','file']).ncrps.mean()
        for (arm,w,step) in models:
            base=f'{arm}_{w}_'
            for m in ['prior','flow','mu_only','sd_only','affine','prior_marg_flow_rank','flow_marg_prior_rank']:
                for ref in ['prior','flow']:
                    rows.append(dict(arm=arm,width=w,step=step,subset=tag,shape=m,reference=ref,
                                     **calc(t.loc[base+ref,step],t.loc[base+m,step])))
    pd.DataFrame(rows).to_csv(HERE/'budget_mechanism_pairs.csv',index=False)
if __name__=='__main__':main()
