"""Predict whether taking an issued backbone-dependent step helps a strong history, without future input."""
import argparse,json
import numpy as np
import pandas as pd
import torch
def weighted_auc(labels,scores,weights):
    labels=np.asarray(labels,dtype=bool)
    a=np.asarray(scores)[labels,None];b=np.asarray(scores)[None,~labels]
    paired=weights[labels,None]*weights[None,~labels]
    return float((paired*((a>b)+.5*(a==b))).sum()/paired.sum())
from utility_scope.dynamics.train import HERE,SOURCES,NAMES,data,prob,domain_baseline

VIEWS={'constant':[], 'activity':[0,1,2], 'disagreement':list(range(25)), 'law_power':list(range(41)), 'law_signed':list(range(71))}
STEPS=[(3,2),(0,1),(4,2)]
def summary(f,view):
    cols=VIEWS[view]
    if not cols:return np.zeros((len(f),0))
    f=f[...,cols];stats=[]
    for sl in (slice(0,5),slice(5,15),slice(15,20)):
        t=f[:,sl];stats.extend([t.mean((1,2,3)),t.std((1,2,3),unbiased=False)])
    return torch.cat(stats,1).numpy().astype('float64')
def package(role):
    ds=data(role,'full');f,g,d,t,refs=ds['data'];meta=pd.DataFrame(ds['meta'])
    raw=dict(meta=meta,refs=refs.numpy(),summaries={v:summary(f,v) for v in VIEWS},scale=meta.domain.map(domain_baseline(ds)).to_numpy(),weight=prob(ds['meta']))
    raw['pairs']={}
    for j,k in STEPS:
        # True alignment equals <future-Ck,Cj-Ck>. It is solely a fit/score target.
        cross=(d[...,j]-d[...,k]-(g[...,k,j]-g[...,k,k])).mean((1,2,3)).numpy()
        en=(g[...,j,j]+g[...,k,k]-2*g[...,k,j]).mean((1,2,3)).numpy().clip(1e-15)
        assert np.allclose(refs[:,j].numpy()-refs[:,k].numpy(),en-2*cross,rtol=.001,atol=1e-8)
        raw['pairs'][j,k]=(cross,en)
    return raw
def fit_one(training,pair,view,lam):
    x=np.concatenate([o['summaries'][view] for o in training]);plus=np.empty(len(x));var=np.empty(len(x));pp=np.empty(len(x))
    i=0
    for o in training:
        a,g=o['pairs'][pair];end=i+len(g);plus[i:end]=a;var[i:end]=g;pp[i:end]=o['weight']/o['scale']/len(training);i=end
    measure=pp*var;measure/=measure.sum()
    mu=measure@x;sd=np.sqrt(measure@((x-mu)**2)).clip(.01)
    z=np.column_stack([np.ones(len(x)),((x-mu)/sd).clip(-6,6)])
    reg=np.eye(z.shape[1])*lam;reg[0,0]=1e-10
    coef=np.linalg.solve(z.T@(measure[:,None]*z)+reg,z.T@(measure*plus/var))
    return dict(mean=mu.tolist(),scale=sd.tolist(),coef=coef.tolist(),lambda_=lam)
def pred(x,entry):
    z=((x-np.array(entry['mean']))/np.array(entry['scale'])).clip(-6,6)
    c=entry['coef'];return (c[0]+z@np.array(c[1:])).clip(0,1)
def rows(role,o,pair,view,entry):
    j,k=pair;cross,en=o['pairs'][pair];w=pred(o['summaries'][view],entry)
    truth=2*cross-en;base=o['refs'][:,k]
    frame=o['meta'].copy()
    frame=frame.assign(role=role,forecast=NAMES[j],baseline=NAMES[k],view=view,weight=w,declared_help=w>.5,actual_help=truth>0,signed_utility=truth,step_energy=en,step_alignment=cross,base_mse=base,full_mse=o['refs'][:,j],pred_mse=base+w*w*en-2*w*cross)
    return frame
def val(frame):
    f=frame.groupby(['domain','file'])[['base_mse','pred_mse','full_mse']].mean().groupby('domain').mean()
    return (f.pred_mse/f[['base_mse','full_mse']].min(1)).mean()
def fit():
    ds={r:package(r) for r in SOURCES};register={};allrows=[]
    for pair in STEPS:
        j,k=pair;key=NAMES[j]+'-'+NAMES[k];register[key]={}
        for v in VIEWS:
            best=np.inf
            for l in ((1.,) if v=='constant' else (.01,.1,1.,10.,100.)):
                net=fit_one([ds[r] for r in SOURCES[:2]],pair,v,l)
                frames=[rows(r,ds[r],pair,v,net) for r in SOURCES[2:]]
                risk=np.mean([np.log(val(df)) for df in frames])
                if risk<best:best=risk;entry=net;selected=frames
            register[key][v]=entry;allrows+=selected
    (HERE/'utility_weights.json').write_text(json.dumps(register,indent=1)+'\n')
    save(pd.concat(allrows),'source')
def score(role):
    ds=package(role);reg=json.loads((HERE/'utility_weights.json').read_text());a=[]
    for pair in STEPS:
        key=NAMES[pair[0]]+'-'+NAMES[pair[1]]
        for v in VIEWS:a.append(rows(role,ds,pair,v,reg[key][v]))
    save(pd.concat(a),role)
def save(tab,name):
    tab.to_csv(HERE/f'utility_{name}_windows.csv.gz',index=False)
    result=[]
    # A pooled AUC can be explained by domain identity. Separate within-domain ranks and each file's two cadences.
    for keys,part in tab.groupby(['role','domain','forecast','baseline','view']):
        a=part.groupby('file')[['pred_mse','base_mse','full_mse','weight']].mean()
        w=prob(part.to_dict('records'))
        auc=weighted_auc(part.actual_help,part.weight,w) if part.actual_help.nunique()>1 else None
        rate=part.groupby(['file','rate'])[['weight','signed_utility']].mean()
        z=[]
        for _,v in rate.groupby(level=0):
            if len(v)>1:z.append([v.weight.iloc[-1]-v.weight.iloc[0],v.signed_utility.iloc[-1]-v.signed_utility.iloc[0]])
        z=np.asarray(z);rho=pd.Series(z[:,0]).rank().corr(pd.Series(z[:,1]).rank()) if len(z)>2 and np.ptp(z[:,0])>0 else None
        result.append(dict(zip(['role','domain','forecast','baseline','view'],keys),files=len(a),windows=len(part),auc=auc,weight=a.weight.mean(),signed_positive_files=int((a.full_mse<a.base_mse).sum()),winner_fraction=float(w@part.actual_help),pred_mse=a.pred_mse.mean(),history_mse=a.base_mse.mean(),full_mse=a.full_mse.mean(),cadence_delta_rank=rho))
    pd.DataFrame(result).to_csv(HERE/f'utility_{name}_summary.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('roles',nargs='+');a=p.parse_args()
    for r in a.roles:
        if r=='train':fit()
        else:score(r)
