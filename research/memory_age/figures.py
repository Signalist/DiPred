"""Fourth-issue curves for all 200 leads at each donor age; figures are 5:2."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .analyze import ROLES
from .common import OUT

def run():
    out=OUT/'figures';out.mkdir(exist_ok=True)
    curves=[];latency=[]
    for role in ROLES:
        for p in sorted((OUT/'scores'/role).glob('*/*.npz')):
            with np.load(p) as a:
                v=a['values'][:,:,:,0].mean(1)
            meta=pd.read_csv(p.with_suffix('.csv.gz'))
            cohort=role+'_'+meta.group.iloc[0] if role in ('long','expanded') else role
            latency.append(meta[['arm','lag','infer_increment_ms']].assign(role=role))
            for row in meta[meta.start==600].itertuples():
                if row.arm in ('map','GF','oldB','always','Native','hold'):
                    curves.append(pd.DataFrame(dict(cohort=cohort,file=row.file,seed=row.seed,arm=row.arm,
                                  age=row.lag,lead=np.arange(1,201),mse=v[row.Index])))
    t=pd.concat(curves).groupby(['cohort','arm','age','lead'],as_index=False).mse.mean()
    t.to_csv(out/'lead-mse.csv.gz',index=False)
    pd.concat(latency).groupby(['arm','lag']).infer_increment_ms.agg(['size','median','mean']).to_csv(OUT/'timing.csv')
    for cohort,q in t.groupby('cohort'):
        w=q.pivot(index='lead',columns=['arm','age'],values='mse')
        for metric in ('mse','gain'):
            fig,ax=plt.subplots(figsize=(10,4));fig.subplots_adjust(left=.115,right=.97,top=.84,bottom=.16)
            if metric=='mse':
                for a,c in [('always','black'),('Native','#929292'),('hold','#8b5cf6')]:
                    ax.plot(w.index,w[(a,0)],label=a,color=c,ls='--',lw=1.2)
            for age,color in zip((1,2,3),('#00697b','#c26a25','#624997')):
                value=w[('map',age)]
                if metric=='gain':value=100*(1-value/w[('oldB',age)])
                ax.plot(w.index,value,color=color,label=f'map, lag {age}',lw=1.6)
            if metric=='gain':ax.axhline(0,color='black',lw=.7)
            ax.set(xlabel='Target lead (frames)',ylabel='Physical MSE' if metric=='mse' else 'MSE reduction vs same-age old B (%)',
                   title=cohort.replace('_',' ')+'  |  fourth issue',xlim=(1,200))
            ax.grid(axis='y',alpha=.17);ax.legend(fontsize=8,ncol=3,loc='best')
            fig.savefig(out/(cohort+'-'+metric+'.png'),dpi=140);plt.close(fig)


if __name__=='__main__':run()
