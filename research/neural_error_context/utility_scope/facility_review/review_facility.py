"""Analyze published numeric rows only. Never open a velocity array or call a predictor."""
import argparse
import hashlib
import itertools
import json
import math
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from lock_audit import HERE,REV,FAC,digest

PRIMARY='obs_expanded_signed_42_1200'
SPATIAL='spatial_signed_42_1200'
NAMES=[PRIMARY,SPATIAL,'spatial_signed_7_1200','spatial_signed_109_1200','spatial_signed_42_2400','phase_time_42_900']
FIELDS=['mse','mean_field','dynamic','lag1','lag4','energy','dot','fluctuation','target_fluctuation','fluct_corr']
PROB=['crps','normalized_crps','pin95','cov90','width90']
def gain(a,b):
    return 100*(1-a/b)
@lru_cache(None)
def bootstrap(n):
    # Exact cluster bootstrap probability mass, via histograms of possible samples.
    points=[];weights=[]
    for bars in itertools.combinations(range(2*n-1),n-1):
        cnt=np.diff((-1,*bars,2*n-1))-1
        points.append(cnt);weights.append(math.factorial(n)/np.prod([math.factorial(c) for c in cnt])/n**n)
    p=np.asarray(weights);assert abs(p.sum()-1)<1e-10
    return np.stack(points),p
def intervals(num,den):
    if len(num)<2:return np.nan,np.nan
    c,p=bootstrap(len(num));r=gain(c@num,c@den)
    ix=np.argsort(r);cs=np.cumsum(p[ix]);return tuple(r[ix[np.searchsorted(cs,v)]] for v in (.025,.975))

def run(role):
    p=REV/f'{role}_point.csv.gz';law=REV/f'{role}_probability.csv.gz'
    if not p.exists() or not law.exists():raise SystemExit('Final CSV not yet available')
    tab=pd.read_csv(p);q=pd.read_csv(law)
    ck=json.loads((FAC/f'{role}_cache.json').read_text())
    bound=json.loads((HERE/'verified_binding.json').read_text())['bindings'][role]
    assert ck['binding']==bound and all(r['binding']==bound for r in ck['records'])
    checks=[]
    for a in ck['records']:
        name=a['registered_identity'] if role=='ntnu' else f"cylinder_flow_test_{int(a['registered_identity']):03d}"
        assert len(a['eligible_origins'])*4==a['denoises'] and len(a['eligible_origins'])==a['forecasts']
        for trial in a['coverage']:
            checks.append(dict(file=name,**trial))
    ch=pd.DataFrame(checks);ch.to_csv(HERE/f'{role}_eligibility.csv',index=False)
    ids=set(zip(ch[ch.keep].file,ch[ch.keep].origin))
    assert ids==set(zip(tab.file,tab.origin))
    ident=dict(role=role,point_sha=digest(p),probability_sha=digest(law),coverage_sha=digest(FAC/f'{role}_cache.json'),
               registered_files=len(ck['records']),registered_windows=len(ch),eligible_windows=len(ids),point_rows=len(tab),query_rows=len(q))
    if tab.empty:
        assert not len(q)
        (HERE/f'{role}_audit.json').write_text(json.dumps(ident,indent=2)+'\n');return
    assert not tab.duplicated(['file','origin','arm','lead']).any()
    ns=tab.arm.nunique()
    assert tab.groupby(['file','origin']).size().eq(20*ns).all()
    assert set(tab.lead)==set(range(1,21));assert tab[FIELDS].notna().all().all()
    by=tab.groupby(['file','group','origin','arm'])
    wins=by[FIELDS].mean()
    for col,cond in [('first',tab.lead==1),('early5',tab.lead<=5),('late5',tab.lead>=16)]:
        wins[col]=tab[cond].groupby(['file','group','origin','arm']).mse.mean()
    assert by[['mean_field','dynamic','lag1','lag4']].nunique().max().max()==1
    r=(wins.mean_field+wins.dynamic-wins.mse).abs()/wins.mse.clip(lower=1e-16)
    assert r.max()<5e-5,r.max()
    w=wins.reset_index();w.to_csv(HERE/f'{role}_window_means.csv.gz',index=False)
    base=w.query("arm=='fforma6'")[['file','origin','mse']].rename(columns={'mse':'base'})
    check=w.merge(base,on=['file','origin'],validate='many_to_one')
    rebuilt=check.base+check.energy-2*check['dot']
    max_rel=((rebuilt-check.mse).abs()/check.mse.clip(lower=1e-16)).max()
    assert np.max(abs(rebuilt-check.mse)/np.maximum(check.base+check.energy+2*abs(check['dot']),1e-12))<1e-5
    ident.update(arms=ns,law_arms=q.arm.nunique(),max_mse_decomposition_rel=float(r.max()),max_rel_to_mse_algebra=float(max_rel))
    assert not q.duplicated(['file','origin','arm','query']).any()
    assert q.groupby(['file','origin','arm'])['query'].nunique().eq(6).all()
    assert q[PROB].notna().all().all()
    reports=[];comparisons=[];groups=[];probs=[]
    scopes={'registered':set(w.file.unique())}
    screener=REV/'facility_overlap_files.csv'
    if screener.is_file():
        f=pd.read_csv(screener);scopes['content_screened']=set(f[(f.role==role)&f.content_screened].file)
    for scope,keep in scopes.items():
        ww=w[w.file.isin(keep)]
        if ww.empty:continue
        fp=ww.groupby(['group','file','arm'])[FIELDS+['first','early5','late5']].mean().reset_index()
        stats=fp.groupby('arm')[FIELDS+['first','early5','late5']].mean().reset_index()
        reports.append(stats.assign(scope=scope))
        domains=ww.groupby(['group','origin','file','arm'])[FIELDS+['early5','late5']].mean().groupby(['group','origin','arm']).mean().reset_index()
        groups.append(domains.assign(scope=scope))
        qp=q[q.file.isin(keep)].groupby(['file','arm','query'])[PROB].mean().groupby(['arm','query']).mean().reset_index()
        probs.append(qp.assign(scope=scope))
        for condition,dd in [('all',ww)]+[(f'origin_{o}',ww[ww.origin==o]) for o in sorted(ww.origin.unique())]:
            ff=dd.groupby(['group','file','arm']).mse.mean().unstack('arm');fd=dd.groupby(['group','file','arm']).dynamic.mean().unstack('arm')
            ss=ff.groupby('group').sum() if role=='ntnu' else ff
            for cand in NAMES:
                for other in ff:
                    lo,hi=intervals(ss[cand].values,ss[other].values)
                    comparisons.append(dict(scope=scope,phase=condition,candidate=cand,reference=other,files=len(ff),clusters=len(ss),wins=int((ff[cand]<ff[other]).sum()),
                                            mse=ff[cand].mean(),ref_mse=ff[other].mean(),gain=gain(ff[cand].mean(),ff[other].mean()),low=lo,high=hi,
                                            dynamic_gain=gain(fd[cand].mean(),fd[other].mean())))
    pd.concat(reports).to_csv(HERE/f'{role}_absolute.csv',index=False)
    pd.DataFrame(comparisons).to_csv(HERE/f'{role}_paired.csv.gz',index=False)
    pd.concat(groups).to_csv(HERE/f'{role}_onset_condition.csv.gz',index=False)
    pd.concat(probs).to_csv(HERE/f'{role}_query_means.csv',index=False)
    (HERE/f'{role}_audit.json').write_text(json.dumps(ident,indent=2)+'\n');print(ident,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('role',choices=['ntnu','meshgraphnets']);run(parser.parse_args().role)
