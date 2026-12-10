"""Real static/linear trend controls fitted only on source or estimated only from X."""
import json
import numpy as np
import pandas as pd
from risk_net import HERE,torch
from trend_net import basis
from train_rel import batch
from fit_state import device,probability
from external_data import ROOT,CACHE
from law import Law
from common import legal
from mean.mean_model import restore
from state_data import file_hash
from evaluate_rel import pair

@torch.inference_mode()
def fitted():
    x,q,y,rows=batch('fit');mu,last,trend=basis(x)
    feats=[last.expand_as(q),q-mu,trend.expand_as(q)]
    Y=y-mu;p=torch.as_tensor(probability(rows),dtype=torch.float64,device=x.device)
    weighted=lambda a:torch.einsum('n,nct->ct',p,a.mean((-1,-2)).double())
    G=torch.stack([torch.stack([weighted(a*b) for b in feats],-1) for a in feats],-2)
    V=torch.stack([weighted(a*Y) for a in feats],-1)
    co=torch.linalg.solve(G+torch.eye(3,device=x.device,dtype=G.dtype)*1.e-16,V.unsqueeze(-1)).squeeze(-1)
    hg=G[:,:,[0,2]][:,:,:,[0,2]];hv=V[:,:,[0,2]]
    history=torch.linalg.solve(hg+torch.eye(2,device=x.device,dtype=G.dtype)*1e-16,hv.unsqueeze(-1)).squeeze(-1)
    return co.float(),history.float()

def linear(x,count):
    t=torch.arange(count,dtype=x.dtype,device=x.device)-(count-1)/2
    last=x[:,:,-count:];slope=(last*t[None,None,:,None,None]).sum(2,keepdim=True)/t.square().sum()
    lead=torch.arange(1,21,dtype=x.dtype,device=x.device)[None,None,:,None,None]+(count-1)/2
    return last.mean(2,keepdim=True)+lead*slope
@torch.inference_mode()
def main():
    device();coef,hco=fitted()
    (HERE/'global_trend_fit.json').write_text(json.dumps(dict(full=coef.cpu().tolist(),history=hco.cpu().tolist())))
    rec=[]
    def score(x,q,y,rows):
        m,last,d=basis(x);l=torch.arange(1,21,dtype=x.dtype,device=x.device)[None,None,:,None,None]
        fields={'global_trend':m+coef[None,:,:,0,None,None]*last+coef[None,:,:,1,None,None]*(q-m)+coef[None,:,:,2,None,None]*d,
           'global_history_trend':m+hco[None,:,:,0,None,None]*last+hco[None,:,:,1,None,None]*d,'linear8':linear(x,8),'linear20':linear(x,20),
           'last_plus_slope4':m+last+l*d/4,'last4_mean':x[:,:,-4:].mean(2,keepdim=True),'last8_mean':x[:,:,-8:].mean(2,keepdim=True)}
        for name,val in fields.items():
            mse=(val-y).square().mean((1,2,3,4))
            rec.extend(dict(**r,arm=name,mse=float(a)) for r,a in zip(rows,mse.cpu().tolist()))
    x,q,y,meta=batch('source_selection');score(x,q,y,[dict(domain='source_nominal',file=r['file'],group=r['re'],origin=r['origin']) for r in meta])
    direct=restore('biv',42,2250);prior=Law('separable')
    for phase in ['confirm','foil']:
        for r in json.loads((ROOT/f'{phase}_cache.json').read_text())['records']:
            p=CACHE/phase/r['cache'];assert file_hash(p)==r['sha256'];d=torch.load(p,map_location='cuda');x,b,v,y=[d[k] for k in ('x','b','v','y')]
            z=legal(x,b,v);q=v+direct.location(z,prior.scale(z))
            score(x,q,y,[dict(domain=r['domain'],file=r['file'],group=r['group'],origin=o) for o in r['origins']])
    df=pd.DataFrame(rec);df.to_csv(HERE/'linear_windows.csv.gz',index=False)
    df.groupby(['domain','arm','file']).mse.mean().groupby(level=[0,1]).mean().to_csv(HERE/'linear_scores.csv')
    d= df.groupby(['domain','arm','file']).mse.mean()
    a=pd.read_csv(HERE/'trend_leads.csv.gz').groupby(['domain','arm','file']).mse.mean()
    comps=[]
    for role in d.index.get_level_values(0).unique():
        for target in ['trend_free_42','trend_free_43','trend_free_44','hist_clean_42']:
            for ref in d.loc[role].index.get_level_values(0).unique():
                comps.append(dict(domain=role,arm=target,ref=ref,**pair(d.loc[role,ref],a.loc[role,target])))
    pd.DataFrame(comps).to_csv(HERE/'linear_pairs.csv',index=False)
if __name__=='__main__':main()
