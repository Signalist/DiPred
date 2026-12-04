import numpy as np
import pandas as pd
from wave_model import ROOT

def main():
    out=[]
    for task,refs,metrics in [('probe',['history','fixed'],['f1','nll','brier']),
                              ('transfer',['history','fixed','amplitude','direct'],['mse'])]:
        frame=pd.read_csv(ROOT/f'{task}_files.csv')
        if task=='transfer':
            direct=pd.read_csv(ROOT/'future_trajectories.csv').query("arm=='direct'")
            frame=pd.concat([frame,direct[['split','file','arm','mse']]],ignore_index=True)
        for role,part in frame.groupby('split'):
            rng=np.random.default_rng(281)
            n=part.file.nunique()
            draws=rng.integers(n,size=(5000,n))
            for metric in metrics:
                wide=part.pivot(index='file',columns='arm',values=metric)
                for ref in refs:
                    def delta(a,b):
                        return 100*(1-a/b) if metric=='mse' else (100 if metric=='f1' else 1)*(a-b)
                    x,y=(wide[a].to_numpy() for a in ('local',ref))
                    low,high=np.percentile(delta(x[draws].mean(1),y[draws].mean(1)),[2.5,97.5])
                    out.append(dict(task=task,split=role,metric=metric,ref=ref,estimate=delta(x.mean(),y.mean()),low=low,high=high,n=n))
    pd.DataFrame(out).to_csv(ROOT/'paired_extra.csv',index=False)
if __name__=='__main__':
    main()
