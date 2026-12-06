"""Source-only audit of support, temporal-horizon and auxiliary-to-native transfer."""
import argparse

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from evidence import HERE, TRAIN,VALID,Support,device
from issued import bundle

KINDS=('short','aux_early','aux20','native_early','native20')

def e2(x):
    return x.flatten(1).square().mean(1)

def moment(y,h,p):
    d=p-h
    e=y-h
    g=e2(d)
    a=(e*d).flatten(1).mean(1)
    m=e2(e)
    r=e2(y-p)
    return torch.stack((m,r,g,a,2*a-g),1)

@torch.no_grad()
def extract(roles):
    device()
    engine=Support()
    for role in roles:
        pack=bundle(role)
        xs,zs,ys=pack['data']
        rs=pack['rows']
        tab=[]
        for j in range(0,len(rs),12):
            a=slice(j,j+12)
            x,z,y=[u[a].cuda() for u in (xs,zs,ys)]
            # The short query at cutoff 16 is independent of the first two support labels.
            support=[]
            for i in (8,12,16):
                h,queries=engine.forecasts(x[:,:,:i].contiguous())
                truth=x[:,:,i:i+4]
                support.append(moment(truth,h,queries[:,:,0]))
            v=engine.transition(x,20)
            f=z[:,:,0]
            nt=z[:,:,5]
            nh=z[:,:,2]
            tasks=(support[2],moment(y[:,:,:4],f[:,:,:4],v[:,:,:4]),moment(y,f,v),
                   moment(y[:,:,:4],nh[:,:,:4],nt[:,:,:4]),moment(y,nh,nt))
            pred=torch.stack([(p[:,4]/(p[:,0]+p[:,1]).clamp_min(1e-12)) for p in support[:2]],1)
            for name,t in zip(KINDS,tasks):
                past=x[:,:,:16] if name=='short' else x
                var=e2(past-past.mean(2,keepdim=True))
                activity=e2(past[:,:,1:]-past[:,:,:-1])/(var+1e-12)
                raw=[dict(rec,role=role,observed_var=float(var[k]),observed_activity=float(activity[k]),
                          support8=float(pred[k,0]),support12=float(pred[k,1]),support_mean=float(pred[k].mean()))
                     for k,rec in enumerate(rs[a])]
                part=pd.DataFrame(raw).assign(task=name)
                part[['history','candidate','energy','alignment','utility']]=t.cpu().numpy()
                tab.append(part)
        pd.concat(tab,ignore_index=True).to_csv(HERE/f'{role}_bridge.csv.gz',index=False)
        print(role,len(rs),flush=True)

def weighted_corr(a,b,w):
    a=np.asarray(a);b=np.asarray(b)
    a=a-np.average(a,weights=w);b=b-np.average(b,weights=w)
    scale=np.average(a*a,weights=w)*np.average(b*b,weights=w)
    return np.average(a*b,weights=w)/np.sqrt(scale) if scale>1e-20 else np.nan

def stat(data):
    df=data.copy()
    w=1/df.groupby('file').origin.transform('size')
    u=df.utility/(df.history+df.candidate).clip(lower=1e-12)
    out={}
    for k in ('observed_activity','support8','support12','support_mean'):
        ra=rankdata(df[k]);rb=rankdata(u)
        c=pd.DataFrame(dict(a=ra,b=rb,file=df.file))
        z=c[['a','b']]-c.groupby('file')[['a','b']].transform('mean')
        out[k+'_rank']=weighted_corr(ra,rb,w)
        out[k+'_within_rank']=weighted_corr(z.a,z.b,w)
    out.update(files=df.file.nunique(),windows=len(df),positive=int((u>0).sum()))
    return out

def fitted(d,features):
    # Fit alpha directly against the observed training future, with an unpenalized intercept.
    var=d.groupby(['role','domain','file']).history.mean().groupby(level=[0,1]).mean()
    e=var.reindex(pd.MultiIndex.from_frame(d[['role','domain']])).to_numpy()
    w=1/(d.groupby(['role','domain','file']).origin.transform('size')*
         d.groupby('role').domain.transform('nunique')*d.groupby(['role','domain']).file.transform('nunique'))
    x=d[features].to_numpy()
    mu=np.average(x,weights=w,axis=0)
    sd=np.sqrt(np.maximum(np.average((x-mu)**2,weights=w,axis=0),1e-8))
    phi=np.column_stack((np.ones(len(x)),np.clip((x-mu)/sd,-8,8)))
    g=(w*d.energy/e).to_numpy()
    b=(w*d.alignment/e).to_numpy()
    reg=np.eye(phi.shape[1])*.03*max(g.sum(),1e-12)
    reg[0,0]=1e-10
    beta=np.linalg.solve((phi.T*g)@phi+reg,phi.T@b)
    return mu,sd,beta

def summarize():
    tr=pd.concat([pd.read_csv(HERE/f'{r}_bridge.csv.gz') for r in TRAIN],ignore_index=True)
    val=pd.concat([pd.read_csv(HERE/f'{r}_bridge.csv.gz') for r in VALID],ignore_index=True)
    assert not set(zip(tr.domain,tr.file))&set(zip(val.domain,val.file))
    methods={'constant':[],'activity':['observed_activity'],'backtest':['observed_activity','support_mean']}
    rows=[];out=[]
    for (r,d,k),test in val.groupby(['role','domain','task']):
        desc=stat(test);rows.append(dict(role=r,domain=d,task=k,**desc))
        for fold in ('all','family_holdout'):
            fit=tr[tr.task.eq(k)]
            if fold!='all':fit=fit[fit.domain.ne(d)]
            for arm,features in methods.items():
                mu,sd,beta=fitted(fit,features)
                phi=np.column_stack((np.ones(len(test)),np.clip((test[features].to_numpy()-mu)/sd,-8,8)))
                a=(phi@beta).clip(0,1)
                new=test.history-2*a*test.alignment+a*a*test.energy
                out.append(test.assign(model=arm,fold=fold,alpha=a,mse=new))
    pd.DataFrame(rows).to_csv(HERE/'bridge_association.csv',index=False)
    d=pd.concat(out,ignore_index=True)
    d.to_csv(HERE/'bridge_predictions.csv.gz',index=False)
    keys=['role','domain','task','fold','model']
    f=d.groupby(keys+['file'])[['mse','history','candidate','energy','alignment','alpha']].mean()
    f.to_csv(HERE/'bridge_files.csv.gz')
    g=f.groupby(level=keys).mean()
    for m in ('history','candidate'):
        g['gain_vs_'+m]=100*(1-g.mse/g[m])
    g.to_csv(HERE/'bridge_domains.csv')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--extract',nargs='+',choices=TRAIN+VALID)
    cfg=p.parse_args()
    if cfg.extract:extract(cfg.extract)
    else:summarize()
