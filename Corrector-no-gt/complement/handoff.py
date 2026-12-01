"""A permanent switch to the independent reference can be scored exactly from archived forecasts."""
import numpy as np
import pandas as pd
from .data import PRIOR, OUT, SEEDS, save

CUTS = (0, 20, 40, 60, 80, 100, 120, 160, 200, 400, 1200)
PERIODS = ((0,20), (20,80), (80,160), (160,200), (0,200), (0,400), (0,800), (760,800), (0,1200), (1160,1200))

def collect(tag):
    archives=[]
    for seed in SEEDS:
        name=f'scores_dev_fno_{seed}_adapt' if tag=='dev' else f'scores_new_cylinder_fno_{seed}'
        with np.load(PRIOR/(name+'.npz')) as a:
            arms=list(a['arms'])
            err={k:a['frames'][:,arms.index(k)].astype('f8') for k in ('native','adapt_alone','adaptblend','openfit')}
            archives.append((seed,a['files'],a['re'],a['start'],err))
    return archives

def switched(err,cut):
    return np.concatenate([err['native'][:,:cut],err['adapt_alone'][:,cut:]],axis=1)

def main():
    dev=collect('dev')
    criterion={}
    for cut in CUTS:
        scores=[]
        for seed,files,res,starts,err in dev:
            a=switched(err,cut)
            scores.extend(zip(res,.5*a[:,:200].mean(1)+.5*a[:,160:200].mean(1)))
        criterion[cut]=float(pd.DataFrame(scores,columns=['re','risk']).groupby('re').risk.mean().mean())
    cut=min(CUTS,key=lambda k:(criterion[k],k))
    save(OUT/'historical_handoff_choice.json',dict(cut=cut,source_dev=criterion,loss='half 1-200, half 161-200 raw MSE; within-Re mean'))
    rows=[]
    for tag in ('dev','historical26'):
        paths=dev if tag=='dev' else collect(tag)
        for seed,files,res,starts,err in paths:
            err=dict(err,hard=switched(err,cut))
            for start,end in PERIODS:
                for arm,a in err.items():
                    for name,re,origin,mse in zip(files,res,starts,a[:,start:end].mean(1)):
                        rows.append((tag,seed,name,re,origin,start+1,end,arm,mse))
    df=pd.DataFrame(rows,columns=['cohort','seed','file','re','origin','first','last','arm','mse'])
    df.to_csv(OUT/'historical_handoff_by_trajectory.csv.gz',index=False)
    conditions=df.groupby(['cohort','re','first','last','arm']).mse.mean().unstack()
    info=[]
    for (tag,lo,hi),group in conditions.groupby(level=['cohort','first','last']):
        rng=np.random.default_rng(42001)
        indices=rng.integers(len(group),size=(8000,len(group)))
        for arm in ('native','adapt_alone','openfit','hard'):
            lhs=group.adaptblend.to_numpy();rhs=group[arm].to_numpy()
            boot=100*(1-lhs[indices].mean(1)/rhs[indices].mean(1))
            info.append((tag,lo,hi,arm,100*(1-lhs.mean()/rhs.mean()),*np.quantile(boot,[.0125,.9875]),int((lhs<rhs).sum()),len(lhs)))
    frame=pd.DataFrame(info,columns=['cohort','first','last','against','blend_gain','low','high','wins','res'])
    frame.to_csv(OUT/'historical_handoff.csv',index=False)
    print('switch at',cut,'frames')
    print(frame.query("cohort=='historical26' and against=='hard'").round(3).to_string(index=False))

if __name__=='__main__':
    main()
