"""Continuous-risk models fitted with equal physical file weights on source labels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
TRAIN=('fit','sim_fit','train')
VALID=('source_selection','sim_validation','valid')
FACILITY=('ntnu','meshgraphnets')
CONTRASTS=('band','spatial_refit','spatial_replace')
RIDGE=.03

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def weights(d):
    g=d.groupby(['role','domain'])
    role=d.groupby('role')
    per_case=g.file.transform('nunique')
    per_role=role.domain.transform('nunique')
    per_file=d.groupby(['role','domain','file']).origin.transform('size')
    w=1/(per_case*per_file*per_role)
    return (w/w.sum()).to_numpy()

def groups(d):
    current=[k for k in d if k.startswith('persist_')]
    time=['rho_area','rho_cross','struct_late_ratio','rho_short_delta','rho_local_spread',
          'freq_peak','freq_low','freq_mid','freq_high','freq_entropy']
    actions=['energy_obs_ratio','angle_history_boundary','angle_recent_trend','early_energy','late_energy']
    common=['log_stride']+current+actions
    rich=common+[k for k in d if k.startswith('backcast_')]
    return {'constant':[],'stride':['log_stride'],'activity':common,
            'turnover':common+time,'shuffled':common+[f'shuffled_{k}' for k in time],
            'signed_context':rich,'signed_turnover':rich+time}

def matrices(d,columns):
    if not columns:return np.empty((len(d),0))
    z=d[columns].to_numpy(dtype=np.float64)
    if not np.isfinite(z).all():raise ValueError('nonfinite features '+str(columns))
    return z

def design(z,mu,std):
    zm=((z-mu)/std).clip(-8,8)
    return np.column_stack([np.ones(len(z)),zm])

def fit(d,columns):
    w=weights(d)
    z=matrices(d,columns)
    mu=w@z
    sd=np.sqrt(np.maximum(w@((z-mu)**2),1e-8))
    x=design(z,mu,sd)
    # Equal contribution of source domains despite different dimensional units.
    square_scale=d.groupby(['role','domain','file']).history.mean().groupby(level=[0,1]).mean()
    scales=square_scale.reindex(pd.MultiIndex.from_frame(d[['role','domain']])).to_numpy()
    w=w/np.maximum(scales,1e-14)
    we=w*d.energy.to_numpy()
    wa=w*d.alignment.to_numpy()
    normal=(x.T*we)@x
    ridge=RIDGE*max(we.sum(),1e-14)
    reg=np.eye(x.shape[1])*ridge
    reg[0,0]=max(we.sum(),1e-14)*1e-10
    b=x.T@wa
    coef=np.linalg.solve(normal+reg,b)
    return dict(columns=columns,mean=mu.tolist(),sd=sd.tolist(),beta=coef.tolist())

def estimate(head,d):
    z=matrices(d,head['columns'])
    x=design(z,np.asarray(head['mean']),np.asarray(head['sd']))
    return x@np.asarray(head['beta'])

def risks(d,alpha,dynamic=False):
    er,pm,en=('history_dynamic','dynamic_alignment','dynamic_energy') if dynamic else ('history','alignment','energy')
    return np.maximum(0,d[er].to_numpy()-2*alpha*d[pm].to_numpy()+alpha**2*d[en].to_numpy())

def evaluate(d,model,name,fold):
    s=d.copy()
    raw=estimate(model,s)
    s['score']=(2*raw-1)*s.energy
    s['coefficient']=raw.clip(0,1)
    s['signed_coefficient']=raw.clip(-1,1)
    s['mse']=risks(s,s.coefficient.to_numpy())
    s['dynamic_mse']=risks(s,s.coefficient.to_numpy(),True)
    s['signed_mse']=risks(s,s.signed_coefficient.to_numpy())
    s['signed_dynamic_mse']=risks(s,s.signed_coefficient.to_numpy(),True)
    best=(s.alignment/s.energy.clip(lower=1e-16)).clip(0,1)
    s['oracle']=risks(s,best.to_numpy())
    s['hard']=np.where(s.score>0,s.native_direction,s.history)
    s['alpha_energy']=s.coefficient**2*s.energy
    s['alpha_alignment']=s.coefficient*s.alignment
    s['model']=name
    s['fold']=fold
    return s

def load(roles):
    s=pd.concat([pd.read_csv(HERE/f'{k}_windows.csv.gz') for k in roles],ignore_index=True)
    s['log_stride']=np.log(s.rate)
    return s

def trail(f):
    t=f['utility'].to_numpy()
    a=f['score'].to_numpy()
    w=(1/f.groupby('file').origin.transform('size')).to_numpy()
    plus=t>0
    if plus.any() and (~plus).any():
        # Weighted AUC computed as an explicit positive-negative comparison.
        v=a[plus,None]-a[None,~plus]
        weights=np.outer(w[plus],w[~plus])
        auc=((v>0)*weights+.5*(v==0)*weights).sum()/weights.sum()
    else:
        auc=np.nan
    return auc,int(plus.sum()),int((a>0).sum())

BASE=['mse','dynamic_mse','signed_mse','signed_dynamic_mse','hard','oracle','history',
      'native_direction','history_dynamic','native_dynamic','fforma6','empirical','ordinary_logit',
      'alpha_energy','alpha_alignment','coefficient']

def summarize(y,stem):
    ids=['fold','role','domain','contrast','model']
    f=y.groupby(ids+['file'])[BASE].mean()
    f.to_csv(HERE/f'{stem}_files.csv.gz')
    m=f.groupby(level=ids).mean().reset_index()
    t=y.groupby(ids).apply(trail)
    t=pd.DataFrame(t.tolist(),index=t.index,columns=['auc','true_positive','predicted_positive']).reset_index()
    m=m.merge(t,on=ids,validate='one_to_one')
    for ref in ('history','native_direction','fforma6','empirical','ordinary_logit'):
        m['gain_over_'+ref]=100*(1-m.mse/m[ref])
    m.to_csv(HERE/f'{stem}_domains.csv',index=False)
    paired=[]
    for ident,part in f.groupby(level=ids[:4]):
        d=part.reset_index().pivot(index='file',columns='model',values=['mse','dynamic_mse'])
        if 'turnover' not in d.mse:continue
        rng=np.random.default_rng(138)
        ix=rng.integers(0,len(d),(6000,len(d)))
        for metric in ('mse','dynamic_mse'):
            for ref in ('activity','shuffled','stride','constant'):
                a,b=d[metric].turnover.values,d[metric][ref].values
                coeff=100*(1-a.mean()/b.mean())
                lim=np.quantile(100*(1-a[ix].mean(1)/b[ix].mean(1)),[.025,.975]) if len(d)>1 else (np.nan,np.nan)
                paired.append(dict(zip(ids[:4],ident),metric=metric,reference=ref,files=len(d),wins=int((a<b).sum()),
                                   gain=coeff,lo=lim[0],hi=lim[1]))
    pd.DataFrame(paired).to_csv(HERE/f'{stem}_paired.csv',index=False)
    return m

def paired_stride(d):
    out=[]
    for (fold,domain,pair,model),part in d.groupby(['fold','domain','contrast','model']):
        if set(part.rate)!={1,2}:continue
        a=part[part.rate.eq(1)]
        b=part[part.rate.eq(2)]
        cols=['domain','file','origin','member','utility','score','history','native_direction','mse']
        q=a[cols].merge(b[cols],on=cols[:4],suffixes=('_1','_2'),validate='one_to_one')
        if q.empty:continue
        du=q.utility_2-q.utility_1
        dp=q.score_2-q.score_1
        q['direction_ok']=.5*(dp==0)+(du*dp>0)
        q['changes_sign']=(q.utility_1>0)!=(q.utility_2>0)
        f=q.groupby('file').direction_ok.mean()
        out.append(dict(fold=fold,domain=domain,contrast=pair,model=model,pairs=len(q),files=len(f),
                        sign_changes=int(q.changes_sign.sum()),mean_matched_direction_accuracy=f.mean()))
    pd.DataFrame(out).to_csv(HERE/'source_cadence_pairing.csv',index=False)

def train():
    tr=load(TRAIN)
    val=load(VALID)
    assert set(zip(tr.domain,tr.file)).isdisjoint(set(zip(val.domain,val.file)))
    cols=groups(tr)
    roles=sorted(val.domain.unique())
    models={};out=[]
    for c in CONTRASTS:
        models[c]={}
        for fold in ['all',*roles]:
            p=tr[tr.contrast.eq(c)]
            v=val[val.contrast.eq(c)]
            if fold!='all':
                p=p[p.domain.ne(fold)]
                v=v[v.domain.eq(fold)]
            assert not p.empty and not v.empty
            models[c][fold]={}
            for name,feat in cols.items():
                m=fit(p,feat)
                models[c][fold][name]=m
                out.append(evaluate(v,m,name,fold))
    data=pd.concat(out,ignore_index=True)
    data.to_csv(HERE/'source_predictions.csv.gz',index=False)
    (HERE/'readout_lock.json').write_text(json.dumps({'models':models,'source':{r:sha(HERE/f'{r}_windows.csv.gz') for r in TRAIN+VALID},'code':sha(Path(__file__)),'ridge':RIDGE},indent=2)+'\n')
    summarize(data,'source')
    paired_stride(data)

def external(roles):
    p=HERE/'readout_lock.json'
    pack=json.loads(p.read_text())
    assert sha(Path(__file__))==pack['code']
    for role,digest in pack['source'].items():assert sha(HERE/f'{role}_windows.csv.gz')==digest
    data=load(roles);out=[]
    for c in CONTRASTS:
        for name,m in pack['models'][c]['all'].items():
            out.append(evaluate(data[data.contrast.eq(c)],m,name,'all'))
    d=pd.concat(out,ignore_index=True)
    d.to_csv(HERE/'facility_predictions.csv.gz',index=False)
    summarize(d,'facility')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--facilities',nargs='+',choices=FACILITY)
    a=p.parse_args()
    if a.facilities:external(tuple(a.facilities))
    else:train()

