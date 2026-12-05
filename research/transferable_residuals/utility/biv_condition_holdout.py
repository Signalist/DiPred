"""Learner-level 5/7 source fold using the corresponding BIV and complete condition holdouts."""
import json
import numpy as np
import pandas as pd
import torch
from biv_defect import ROOT,bpath,all_direction,direction,restore_biv,constants,apply,file_hash
from biv_anchored import fit2,physical
from dynamics import train,Evolution
from utility_fit import device,preload
from utility_eval import metrics
from utility_rebuttal import fit_linear


def subset(all_data,ids):
    return tuple(x[ids] for x in all_data[:4])+([all_data[-1][i] for i in ids],)


def main():
    device()
    a=preload('fit');va=preload('source_selection');rows=a[-1];hidden={11420.,24204.}
    fit=subset(a,[i for i,r in enumerate(rows) if r['re'] not in hidden])
    test=subset(a,[i for i,r in enumerate(rows) if r['re'] in hidden])
    train(42,fit,va,'utility_evolution_5conditions')
    with torch.inference_mode():
        op=Evolution().cuda().eval();op.load_state_dict(torch.load(ROOT/'utility_evolution_5conditions.pt')['weights'])
        law=fit_linear(fit,ROOT/'utility_linear_5conditions.pt')
        m=restore_biv('biv',42,2250)
        bp=ROOT.parent/'mean/fit_holdout/biv_42_2250.pt'
        ck=torch.load(bp);m.load_state_dict(ck['weights'])
        co={};six={}
        w=bpath(fit,m)
        for name in ['evolution','kinematic','linear']:
            de=all_direction(name,fit[0],w,op,law)
            co[name]=fit2(fit,w,de)
            six[name]=constants(fit[0],w,de,fit[3],fit[-1])
        (ROOT/'utility_biv_5conditions.json').write_text(json.dumps(dict(fit_groups=sorted({r['re'] for r in fit[-1]}),
                   held_groups=sorted(hidden),biv_sha256=file_hash(bp),two={k:v.tolist() for k,v in co.items()},
                   six={k:v.tolist() for k,v in six.items()}),indent=2))
        raw=[]
        for role,data in [('fit_five',fit),('held_two',test),('source_three',va)]:
            w=bpath(data,m);z,_,s,e,rows=data
            for i in range(0,len(w),6):
                ix=slice(i,i+6);zz,ww,ee=z[ix],w[ix],e[ix];forecasts={'biv':ww,'strong':torch.zeros_like(ww)}
                for arm in co:
                    d=direction(arm,zz,ww,op,law)
                    forecasts['anchored_'+arm]=physical(ww,d,co[arm]);forecasts['six_'+arm]=apply(zz,ww,d,six[arm])
                for name,pred in forecasts.items():
                    vs=metrics(ee,pred,ww);arr=torch.stack(list(vs.values()),1).tolist()
                    raw.extend(dict(role=role,arm=name,**r,**dict(zip(vs,v))) for r,v in zip(rows[ix],arr))
        p=pd.DataFrame(raw);p.to_csv(ROOT/'utility_biv_5conditions_windows.csv.gz',index=False)
        cols=['mse','dynamic','mean','first','early','late','lag1','lag4','positive_gain','negative_cost','harmful_window']
        tab=p.groupby(['role','arm','re','file'])[cols].mean().groupby(['role','arm','re']).mean()
        tab.to_csv(ROOT/'utility_biv_5conditions_by_condition.csv')
        tab.groupby(['role','arm']).mean().to_csv(ROOT/'utility_biv_5conditions_scores.csv')


if __name__=='__main__':main()
