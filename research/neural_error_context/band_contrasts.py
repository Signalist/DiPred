"""Trajectory-paired secondary frequency evidence, with fixed primary baselines."""
import pandas as pd
from pathlib import Path
from report_fields import ROOT,contrast

def build(role):
    band=pd.read_csv(ROOT/f'band_{role}_leads.csv.gz')
    main=pd.read_csv(ROOT/f'unified_{role}_point.csv.gz')
    cols=['domain','file','rate','origin','arm','lead','mse','dynamic','lag1','lag4']
    d=pd.concat([band[cols],main[main.arm.isin(['neural/mixed/xonly/42','exact12_42','weighted12_42','neural/mixed/generic/42'])][cols]])
    out=[]
    for dom,sub in d.groupby('domain'):
        for cadence,group in [('both',sub),*((str(a),b) for a,b in sub.groupby('rate'))]:
            for segment,dd in [('all',group),('first5',group[group.lead<=5]),('last5',group[group.lead>=16])]:
                for m in (['mse','dynamic','lag1','lag4'] if segment=='all' else ['mse']):
                    t=dd.groupby(['file','arm'])[m].mean().unstack()
                    for ref in t:
                        if ref!='band_signed_42':out.append(dict(domain=dom,cadence=cadence,segment=segment,metric=m,reference=ref,**contrast(t.band_signed_42,t[ref])))
    pd.DataFrame(out).to_csv(ROOT/f'band_{role}_contrasts.csv',index=False)
if __name__=='__main__':
    import sys
    build(sys.argv[1])
