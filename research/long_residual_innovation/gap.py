"""Hold the current trajectory state fixed when comparing the two published correctors' directions."""
import pandas as pd
import torch
from .core import *
from .data import measured
from .score import residual_parts

@torch.no_grad()
def local():
    configure();e=Engine(42);rows=[]
    for role in ('fit','selection','locked12','historical22','short_extra'):
        h,y,meta=measured(role,200)
        for prefix in ('mean318','corr'):
            for s in range(0,len(h),6):
                x=h[s:s+6].cuda();target=y[s:s+6].cuda()
                for j,(hist,b,f,m,_) in enumerate(e.issue(x,10,prefix)):
                    alt=b+e.corr(x,hist,b,j*20)
                    base=f+m
                    v=residual_parts(alt.double().unsqueeze(1),base.double().unsqueeze(1),target[:,j:j+1].double())
                    a={k:z.cpu().numpy()[:,0] for k,z in v.items()}
                    for i,r in enumerate(meta[s:s+len(x)]):
                        for c,ch in enumerate(('u','v')):
                            rows.append(dict(role=role,history=prefix,file=r['file'],start=r['start'],group=r['group'],
                                block=j+1,channel=ch,**{k:z[i,c] for k,z in a.items()}))
    pd.DataFrame(rows).to_csv(OUT/'historical-same-state.csv.gz',index=False,float_format='%.10g')

def factorial():
    a=pd.read_csv(OUT/'file-seed-channel.csv.gz').query('seed==42')
    keys=['role','period','file'];p=a.groupby(keys+['model']).mse.mean().unstack()
    z=pd.DataFrame(index=p.index)
    z['baseline']=p.mean318
    z['mean_effect']=p.mean318-p.corr_mean
    z['dynamic_effect']=p.mean318-p.corr_dynamic
    z['both']=p.mean318-p['corr']
    z['interaction']=z.both-z.mean_effect-z.dynamic_effect
    z.to_csv(OUT/'historical-factorial.csv')
    z.groupby(level=['role','period']).mean().to_csv(OUT/'historical-gap.csv')
if __name__=='__main__':
    import sys
    factorial() if 'summarize' in sys.argv else local()
