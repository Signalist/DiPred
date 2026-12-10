"""Collect completed validation receipts; report their seed and budget dependence separately from independent replay."""
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;REV=HERE.parent/'reverse_observer'

def run():
    win=[];steps=[]
    for p in sorted(REV.glob('spatial_*_curve.csv')):
        _,arm,s,b,_=p.stem.split('_');b=int(b);s=int(s);t=pd.read_csv(p)
        if not (len(t)==b+1 and t.step.max()==b):continue
        val=t.dropna(subset=['criterion']);best=val.loc[val.criterion.idxmin()];assert np.isfinite(best.criterion)
        d=pd.read_csv(REV/(p.stem[:-6]+'_windows.csv.gz'));d=d.groupby(['role','domain','file'],as_index=False)[['mse','center','base','first5','last5']].mean();d['seed']=s;d['budget']=b;d['arm']=arm;win.append(d);g=d.groupby(['role','domain'])[['mse','base']].mean();score=np.log((g.mse/g.base).groupby('role').mean()).mean();assert abs(score-best.criterion)<2e-5
        steps.append(dict(arm=arm,seed=s,budget=b,selected=int(best.step),selected_criterion=score,terminal_criterion=float(val.iloc[-1].criterion),trained_updates=int(t.step.max()),selected_at_boundary=bool(best.step==b)))
    all=pd.concat(win);all.to_csv(HERE/'additional_source_files.csv.gz',index=False);g=all.groupby(['role','domain','arm','seed','budget'],as_index=False)[['mse','center','base','first5','last5']].mean();g['gain_vs_own_center_pct']=100*(1-g.mse/g.center);g.to_csv(HERE/'additional_source_domains.csv',index=False);pd.DataFrame(steps).to_csv(HERE/'additional_source_steps.csv',index=False)
    print(pd.DataFrame(steps).sort_values(['budget','seed','arm']).to_string(index=False))
if __name__=='__main__':run()
