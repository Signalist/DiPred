"""Re-issue the frozen history and full interventions on the registered convection cases."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from core import HERE,SCOPE,FixedHistory,representation,file_hash
from fit_state import device
from seven_bank import SevenBank
from issue_matched import MatchedAffineIssue
from issue_fixed import FixedHead
from history import experts
from state_data import digest
MET=['mse','mean_field','dynamic','lag1','lag4']

@torch.inference_mode()
def audit():
    point=SCOPE/'convection_point.csv.gz';df=pd.read_csv(point)
    idx=['rayleigh','prandtl','file','member','origin'];assert not df.duplicated(idx+['arm','lead']).any()
    assert set(df.lead)==set(range(1,21)) and df.groupby(idx+['arm']).lead.nunique().eq(20).all()
    cases=df.groupby(idx+['arm'])[MET].mean().reset_index()
    assert (cases.mse-cases.mean_field-cases.dynamic).abs().max()<5e-8
    files=cases.groupby(['rayleigh','file','arm'])[MET].mean().reset_index()
    files.to_csv(HERE/'convection_review_files.csv',index=False)
    cases.to_csv(HERE/'convection_review_windows.csv.gz',index=False)
    c=[];rng=np.random.default_rng(92017)
    for scope,gkey in [('all',[]),('Ra',['rayleigh']),('start',['origin']),('Ra_start',['rayleigh','origin'])]:
        chunks=cases.groupby(gkey[0] if len(gkey)==1 else gkey) if gkey else [('all',cases)]
        for key,g in chunks:
            if not isinstance(key,tuple):key=(key,)
            context=dict(scope=scope,rayleigh='all',origin='all');context.update(dict(zip(gkey,key)))
            vals=g.groupby(['rayleigh','file','arm'])[MET].mean().reset_index()
            for seed in [42,7,109]:
                name=f'fixed_signed_{seed}'
                for ref in ['matched_affine_1200',f'fixed_history_{seed}',f'fixed_power_{seed}',f'fixed_raw_{seed}','fixed_history_center','fforma6','empirical','level_ar','native','strong','simple']:
                    for col in MET:
                        t=vals.pivot(index=['rayleigh','file'],columns='arm',values=col)
                        a,b=t[name].to_numpy(),t[ref].to_numpy()
                        gain=100*(1-a.mean()/b.mean())
                        r=t.groupby('rayleigh')[[name,ref]].mean()
                        if len(r)>1:
                            zz=rng.integers(0,len(r),size=(4096,len(r)))
                            lo,hi=np.percentile(100*(1-r[name].values[zz].mean(1)/r[ref].values[zz].mean(1)),[2.5,97.5])
                            loo=100*(1-(r[name].sum()-r[name])/(r[ref].sum()-r[ref]))
                        else:
                            lo=hi=np.nan;loo=pd.Series([np.nan])
                        c.append(dict(**context,arm=name,reference=ref,metric=col,physical=a.mean(),baseline=b.mean(),gain=gain,files=len(t),file_wins=(a<b).sum(),Ra=len(r),Ra_wins=(r[name]<r[ref]).sum(),Ra_bootstrap_low=lo,Ra_bootstrap_high=hi,leave_one_Ra_min=loo.min(),leave_one_Ra_max=loo.max()))
    pd.DataFrame(c).to_csv(HERE/'convection_review_pairs.csv.gz',index=False)
    base=Path(os.environ.get('DIPRED_UTILITY_SCOPE_CACHE','/tmp/dipred-utility-scope-cohorts'))/'rayleigh_benard'
    receipts=json.loads((SCOPE/'cohorts/rayleigh/cache.json').read_text())['records']
    lockpath=SCOPE/'fixed_center/prospective_lock.json';bound=json.loads((SCOPE/'cohorts/rayleigh/binding.json').read_text())
    assert bound['model_sha']==file_hash(lockpath)
    center=MatchedAffineIssue();hist={s:FixedHistory(s) for s in (42,7,109)}
    full={s:FixedHead('signed',s) for s in (42,7,109)}
    bank=SevenBank();errors=[];xy=[];pair_diffs=[]
    for i,rec in enumerate(receipts):
        pt=base/f'{i:03}.pt';assert file_hash(pt)==rec['cache_sha'] and rec['denoises']==4*rec['native_calls']==8
        raw=torch.load(pt,map_location='cpu');x,b,v=[raw[k].cuda() for k in ('x','b','v')]
        assert digest(x)==rec['x_sha'] and digest(raw['y'])==rec['y_sha']
        bf=bank(x,b,v);cf=center.from_fields(x,bf)
        f,p,t=representation(x,bf,'full')
        preds={'matched_affine_1200':cf,'level_ar':experts(x)[:,:,3]}
        for s in hist:
            preds[f'fixed_signed_{s}']=full[s].from_features(cf,f,p)
            preds[f'fixed_history_{s}'],hc,_=hist[s].from_bank(x,bf,True)
            preds['fixed_history_center']=hc
        plain=hist[42](x);assert (plain-preds['fixed_history_42']).abs().max()<8e-6
        y=raw['y'].cuda()
        xy.append(torch.cat([x,y],2).flatten().cpu())
        for name,pr in preds.items():
            lead=(pr-y).square().mean((1,3,4)).cpu().numpy()
            official=df[(df.arm==name)&(df.file==rec['file'])].pivot(index='origin',columns='lead',values='mse').sort_index().to_numpy()
            errors.append(dict(file=rec['file'],arm=name,elements=lead.size,max_abs=np.abs(lead-official).max()))
    for i,a in enumerate(xy):
        for j,b in enumerate(xy[:i]):pair_diffs.append(dict(first=receipts[i]['file'],second=receipts[j]['file'],relative_rms=float((a-b).square().mean().sqrt()/((a.square().mean()+b.square().mean())/2).sqrt())))
    pd.DataFrame(pair_diffs).to_csv(HERE/'convection_relative_distances.csv',index=False)
    errs=pd.DataFrame(errors);errs.to_csv(HERE/'convection_physical_reissue.csv',index=False)
    assert errs.max_abs.max()<5e-7
    (HERE/'convection_review_identity.json').write_text(json.dumps(dict(score_sha=file_hash(point),freeze_sha=bound['model_sha'],n_files=len(receipts),distinct_x=len({r['x_sha'] for r in receipts}),distinct_y=len({r['y_sha'] for r in receipts}),n_windows=len(cases[cases.arm=='native']),n_Ra=df.rayleigh.nunique(),score_rows=len(df),n_arms=df.arm.nunique(),reissued_leads=int(errs.elements.sum()),max_reissued_error=errs.max_abs.max(),min_file_relative_rms=min(r['relative_rms'] for r in pair_diffs)),indent=2)+'\n')
if __name__=='__main__':device();torch.set_num_threads(1);audit()
