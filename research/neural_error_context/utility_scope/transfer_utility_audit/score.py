"""Audit forecasts from pre-existing utility regressions, using only a completed frozen cache."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
SCOPE=HERE.parent
REV=SCOPE/'reverse_observer'
sys.path.insert(0,str(REV))
from issued import Library
from train_repair import load_reverse
from fit_state import device
from cohorts.ntnu.new_panel import iteration,verified

CROSS=SCOPE/'utility_crossfit'
sys.path.insert(0,str(CROSS))
spec=importlib.util.spec_from_file_location('source_utility_band',CROSS/'issue.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
from extract import observed_features,square
from crossfit import roc_auc_score

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def run(role):
    final=REV/(role+'_point.csv.gz')
    if not final.exists() or not (SCOPE/'cohorts/ntnu'/(role+'_cache.json')).exists():
        raise RuntimeError('Run only after formal file-level issuance has completed.')
    binding=verified(role)
    device();lib=Library()
    names=['activity','power','raw','backpower','signed']
    models={a:module.BandUtility(a,'clean') for a in names}
    rows=[]
    for obs,target,meta in iteration(role):
        x,b,v=[obs[k].cuda() for k in ('x','b','v')]
        z=lib(x,b,v)
        h,n=z[:,:,2],z[:,:,5];d=n-h
        var,_=observed_features(x)
        pred={}
        for a,m in models.items():
            hard,score,en=m.from_fields(x,z)
            predicted_u=score*(en+.05*var)
            weight=(.5*(1+predicted_u/en.clamp_min(1e-16))).clamp(0,1).float()
            soft=h+weight[:,None,None,None,None]*d
            pred[a]=(score,predicted_u,weight,hard,soft)
        y=target.cuda()
        risk_h=square(h-y);risk_n=square(n-y);u=risk_h-risk_n;en=square(d)
        beta=(((y-h)*d).flatten(1).mean(1)/en.clamp_min(1e-16)).clamp(0,1)
        floor=square(y-h-beta[:,None,None,None,None]*d)
        for a,(score,pu,weight,hard,soft) in pred.items():
            vals=[score,pu,weight,u,en,risk_h,risk_n,square(hard-y),square(soft-y),floor,square(.5*(h+n)-y),square((soft-y)-(soft-y).mean(2,True))]
            for rr,vs in zip(meta,torch.stack(vals,1).cpu().tolist()):
                rows.append(dict(rr,inputs=a,**dict(zip(('score','estimated_u','coef','u','energy','history','native_band','hard','continuous','bounded_oracle','half','dynamic'),vs))))
    if not rows:
        (HERE/(role+'_empty.json')).write_text(json.dumps(dict(binding=binding,reason='no eligible windows'))+'\n')
        return
    d=pd.DataFrame(rows)
    keys=['file','origin']
    official=pd.read_csv(final)
    baseline=['T','B','mix_expanded_ridge','mix_expanded_logit','fforma6','empirical','native','simple_refit','plain_strong_900']
    orig=official[official.arm.isin(baseline)].groupby(keys+['arm']).mse.mean().unstack()
    d=d.merge(orig,on=keys,validate='many_to_one')
    assert np.allclose(d.history,d['T'],rtol=2e-5,atol=1e-8)
    assert np.allclose(d.native_band,d['B'],rtol=2e-5,atol=1e-8)
    d.to_csv(HERE/(role+'_windows.csv'),index=False)
    out=[]
    for lab,g in [('all',d)]+[(f'condition_{k}',v) for k,v in d.groupby('group')]+[(f'origin_{k}',v) for k,v in d.groupby('origin')]:
        for arm,s in g.groupby('inputs'):
            f=s.groupby('file')[['history','native_band','hard','continuous','bounded_oracle','half','dynamic',*baseline]].mean().mean()
            t=(s.u>0);n=len(t);both=t.any() and not t.all()
            acc=.5*((s.loc[t,'score']>0).mean()+(s.loc[~t,'score']<=0).mean()) if both else np.nan
            out.append(dict(scope=lab,inputs=arm,files=s.file.nunique(),windows=n,positive=int(t.sum()),pred_positive=int((s.score>0).sum()),balanced_acc=acc,auc=roc_auc_score(t,s.score) if both else np.nan,**f.to_dict()))
    pd.DataFrame(out).to_csv(HERE/(role+'_scores.csv'),index=False)
    (HERE/(role+'_identity.json')).write_text(json.dumps(dict(binding=binding,registered_point_sha=sha(final),utility_weights_sha=sha(CROSS/'band_source_ridges.pt'),source_commit='6324ba1b',source_code=sha(CROSS/'issue.py'),window_scores=sha(HERE/(role+'_windows.csv'))),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('role',choices=['ntnu','meshgraphnets']);run(p.parse_args().role)
