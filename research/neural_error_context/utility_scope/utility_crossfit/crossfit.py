"""File-disjoint validation and domain-excluded fitting of issue-time utility predictors."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
# The shared image has an unreadable, unrelated h5py metadata directory. The
# installed sklearn supports falling back to distutils when setuptools is absent.
import sys
previous_pkg_resources=sys.modules.get('pkg_resources')
sys.modules['pkg_resources']=None
try:
    from sklearn.experimental import enable_hist_gradient_boosting
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.metrics import roc_auc_score
finally:
    if previous_pkg_resources is None:sys.modules.pop('pkg_resources',None)
    else:sys.modules['pkg_resources']=previous_pkg_resources
from threadpoolctl import threadpool_limits
from extract import HERE,FIT,VAL,DEV,PAIRS

AC=[f'ac{i}' for i in range(7)]
PWR=['d0','d3','d4']
RAW=['d1','d2']
CP=[f'ctx{i}' for i in list(range(40))+list(range(61,101))]
CS=[f'ctx{i}' for i in list(range(40,61))+list(range(101,122))]
ARMS={'constant':[],'activity':AC,'power':AC+PWR,'raw':AC+PWR+RAW,'backpower':AC+PWR+RAW+CP,'signed':AC+PWR+RAW+CP+CS}
TINY=1e-12

def weights(d):
    # A physical file and all of its members/origins remain together.
    geom=d.groupby(['role','domain']).file.transform('nunique')
    nw=d.groupby(['role','domain','file']).file.transform('size')
    nd=d.groupby('role').domain.transform('nunique')
    w=(1/(nw*geom*nd)).to_numpy();return w/w.sum()

def features(tab,cols):
    if cols:return np.nan_to_num(tab[cols].values.astype(np.float64),nan=0.,posinf=30.,neginf=-30.)
    return np.zeros((len(tab),1))

def predict(train,test,cols,kind):
    xq=features(test,cols);xp=features(train,cols);w=weights(train)
    a=train.u.to_numpy()/(train.en.to_numpy()+.05*train['var'].to_numpy())
    # A signed coefficient can be very large on almost-degenerate issues; robust clipping is fixed on training.
    a=np.clip(a,-8.,8.)
    e=np.log(np.maximum(train.en.to_numpy()/train['var'].to_numpy(),1e-12))
    t=np.stack([a,e],1)
    if not cols:
        center=w@t
        return np.repeat(center[None,:],len(xq),axis=0)
    mu=w@xp;sd=np.sqrt(np.maximum(w@((xp-mu)**2),1e-8))
    xp=np.clip((xp-mu)/sd,-8,8);xq=np.clip((xq-mu)/sd,-8,8)
    if kind=='tree':
        out=[]
        for j in range(2):
            m=HistGradientBoostingRegressor(max_iter=48,max_leaf_nodes=7,max_bins=48,min_samples_leaf=24,l2_regularization=1.,learning_rate=.08,early_stopping=False,random_state=42)
            m.fit(xp,t[:,j],sample_weight=w*len(train));out.append(m.predict(xq))
        return np.stack(out,1)
    mdl=Ridge(alpha=.03,fit_intercept=True,solver='cholesky')
    mdl.fit(xp,t,sample_weight=w);return mdl.predict(xq)

def run_pair(data,pair):
    d=data[data.pair==pair].reset_index(drop=True)
    pool=d[d.role.isin(FIT)];evaluation=d[d.role.isin(VAL+DEV)].copy()
    result=[];fid=['role','domain','file','member','origin','rate','group','sign']
    for excluded in ['ALL']+sorted(pool.domain.unique()):
        use=pool if excluded=='ALL' else pool[pool.domain!=excluded]
        ev=evaluation if excluded=='ALL' else evaluation[(evaluation.domain==excluded)&evaluation.role.isin(VAL)]
        if not len(ev):continue
        for mode in ('clean','reflected_training'):
            train=use.query('sign==1') if mode=='clean' else use
            for name,cols in ARMS.items():
                # Tree cross-domain audit for the primary B−T contrast. Ridge checks all pairs and all domains.
                kinds=['ridge']
                if pair=='band' and name in ('activity','power','raw','signed'):kinds+=['tree']
                if pair=='reverse_replace' and excluded=='ALL' and name in ('activity','power','raw','signed'):kinds+=['tree']
                for label in kinds:
                    p=predict(train,ev,cols,label);r=ev[fid+['u','var','en','align','hmse','nmse','hdyn','ndyn']].copy()
                    r['score']=p[:,0];r['logenergy']=p[:,1];r['readout']=label;r['inputs']=name
                    r['excluded']=excluded;r['training']=mode;r['pair']=pair
                    result.append(r)
    res=pd.concat(result,ignore_index=True)
    res.to_pickle(HERE/f'{pair}_predictions.pkl.gz',compression='gzip')
    return res

def scored(d):
    d=d.copy();d['u_norm']=d.u/(d.en+.05*d['var']);d['truth']=d.u>0
    d['accept']=d.score>0;d['correct']=d.truth==d.accept
    d['routed']=np.where(d.accept,d.nmse,d.hmse);d['rdyn']=np.where(d.accept,d.ndyn,d.hdyn)
    d['oracle']=np.minimum(d.nmse,d.hmse)
    d['abserr']=(d.score-d.u_norm).abs();d['energyerr']=(d.logenergy-np.log(np.maximum(d.en/d['var'],1e-12))).abs()
    d['ps']=np.sign(d.score);d['pms']=np.sign(d.u)
    key=['pair','training','excluded','sign','domain','role','readout','inputs']
    records=[];frows=[]
    for ix,t in d.groupby(key,sort=False):
        row=dict(zip(key,ix));f=t.groupby('file')[['hmse','nmse','routed','oracle','hdyn','ndyn','rdyn','u','en','align','u_norm','correct','accept','truth','abserr','energyerr','score']].mean()
        w=1/t.groupby('file').file.transform('size');w=w.to_numpy()/w.sum()
        pre=np.sum(w*t.truth);mask=t.truth.to_numpy();y=t.accept.to_numpy()
        bal=(np.average(y[mask],weights=w[mask])+np.average(~y[~mask],weights=w[~mask]))/2 if 0<pre<1 and mask.any() and (~mask).any() else np.nan
        auc=roc_auc_score(t.truth,t.score,sample_weight=w) if t.truth.nunique()>1 else np.nan
        corr=spearmanr(f.u_norm,f.score)[0] if len(f)>2 and f.score.nunique()>1 and f.u_norm.nunique()>1 else np.nan
        vals=f.mean().to_dict()
        rec=dict(**row,files=len(f),windows=len(t),auc=auc,balanced_accuracy=bal,file_spearman=corr,**vals)
        rec.update(gain_history=100*(1-vals['routed']/vals['hmse']),gain_native=100*(1-vals['routed']/vals['nmse']),
                   dyn_history=100*(1-vals['rdyn']/vals['hdyn']),dyn_native=100*(1-vals['rdyn']/vals['ndyn']))
        records.append(rec);frows.append(f.reset_index().assign(**row))
    return pd.DataFrame(records),pd.concat(frows,ignore_index=True)

def stress(res):
    kk=['pair','training','excluded','role','domain','file','member','origin','rate','readout','inputs']
    cols=kk+['score','u','en','nmse','hmse']
    a=res[res.sign==1][cols];a=a.merge(res[res.sign==-1][cols],on=kk,suffixes=('_orig','_flip'),validate='one_to_one')
    a['sensitivity']=a.score_orig-a.score_flip
    strong=np.sign(a.u_orig)!=np.sign(a.u_flip);a['changes']=strong
    a['both_correct']=np.where(strong,(a.score_orig>0)==(a.u_orig>0),False)&((a.score_flip>0)==(a.u_flip>0))
    a['pred_switch']=(a.score_orig>0)!=(a.score_flip>0)
    a['right_order']=np.where(a.sensitivity==0,.5,(a.sensitivity*(a.u_orig-a.u_flip)>0).astype(float))
    a['en_change']=(a.en_orig-a.en_flip).abs()/(a.en_orig+1e-14)
    keys=['pair','training','excluded','role','domain','readout','inputs'];parts=[]
    for name,b in [('all',a),('opposite_utility',a[strong])]:
        f=b.groupby(keys+['file'])[['changes','both_correct','pred_switch','right_order','en_change']].mean()
        t=f.groupby(level=keys).mean().reset_index();t['subset']=name;parts.append(t)
    return pd.concat(parts,ignore_index=True)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('pair',choices=PAIRS);p=ap.parse_args().pair
    data=pd.concat([pd.read_pickle(HERE/(r+'_observables.pkl.gz')) for r in FIT+VAL+DEV],ignore_index=True)
    with threadpool_limits(limits=1):res=run_pair(data,p)
    tab,f=scored(res);tab.to_csv(HERE/f'{p}_scores.csv.gz',index=False);f.to_csv(HERE/f'{p}_files.csv.gz',index=False)
    stress(res).to_csv(HERE/f'{p}_stress.csv.gz',index=False)
    print(p,len(res),len(f),flush=True)
