"""Fit and serve the prespecified conventional B/T utility heads. Their bank is already issued."""
import argparse
import numpy as np
import pandas as pd
import torch
from crossfit import ARMS,weights,features,Ridge
from extract import HERE,FIT,REV,prepared,load_reverse,observed_features,direction_features,square
from fit_state import device

def fit():
    f=pd.concat([pd.read_pickle(HERE/f'{r}_observables.pkl.gz').query("pair=='band'") for r in FIT],ignore_index=True)
    out={}
    for tr,src in [('clean',f.query('sign==1')),('reflect',f)]:
        w=weights(src)
        u=np.clip(src.u/(src.en+.05*src['var']),-8.,8.)
        e=np.log(np.maximum(src.en/src['var'],1e-12))
        for name,cols in ARMS.items():
            if name=='constant':continue
            x=features(src,cols);mu=w@x;scale=np.sqrt(np.maximum(w@((x-mu)**2),1e-8))
            xx=np.clip((x-mu)/scale,-8,8);target=np.stack([u,e],1)
            model=Ridge(alpha=.03,fit_intercept=True,solver='cholesky').fit(xx,target,sample_weight=w)
            out[tr+'_'+name]=dict(mu=torch.tensor(mu),scale=torch.tensor(scale),coef=torch.tensor(model.coef_.T),bias=torch.tensor(model.intercept_))
    torch.save(out,HERE/'band_source_ridges.pt')

class BandUtility:
    def __init__(self,inputs='signed',training='clean'):
        device();self.inputs=inputs
        self.p={k:v.cuda() for k,v in torch.load(HERE/'band_source_ridges.pt',map_location='cpu')[training+'_'+inputs].items()}
        self.rev=load_reverse('expanded') if inputs in ('signed','backpower') else None

    @torch.no_grad()
    def from_fields(self,x,z):
        h=z[:,:,2];n=z[:,:,5];d=n-h;en=square(d);var,obs=observed_features(x)
        fields={f'ac{i}':t for i,t in enumerate(obs)}
        fields.update({f'd{i}':t for i,t in enumerate(direction_features(x,d,h,en,var))})
        if self.rev is not None:
            c=prepared(x,z,self.rev,'signed')[0].flatten(1,3);f=torch.cat([c.mean(1),c.std(1,unbiased=False)],-1)
            fields.update({f'ctx{i}':f[:,i] for i in range(f.shape[-1])})
        a=torch.stack([fields[k] for k in ARMS[self.inputs]],1).double()
        pred=((a-self.p['mu'])/self.p['scale']).clamp(-8,8)@self.p['coef']+self.p['bias']
        mask=pred[:,0]>0
        return torch.where(mask[:,None,None,None,None],n,h),pred[:,0],en

def check():
    from issued import bundle
    p=bundle('source_selection');x,z,_=p['data'];q=pd.read_pickle(HERE/'band_predictions.pkl.gz')
    rows=[]
    for name in ('activity','power','raw','backpower','signed'):
        runtime=BandUtility(name)
        _,score,en=runtime.from_fields(x[:4].cuda(),z[:4].cuda())
        t=q.query("role=='source_selection' and sign==1 and excluded=='ALL' and training=='clean' and readout=='ridge' and inputs==@name").iloc[:4]
        err=np.max(abs(t.score.to_numpy()-score.cpu().numpy()))
        assert err<1e-4,(name,err);assert (t.score.to_numpy()>0).tolist()==(score.cpu().numpy()>0).tolist()
        rows.append(dict(inputs=name,n=4,max_abs_score=err))
    pd.DataFrame(rows).to_csv(HERE/'runtime_check.csv',index=False)
if __name__=='__main__':
    fit();check()
