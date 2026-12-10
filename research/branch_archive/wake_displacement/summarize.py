"""Aggregate origins and seeds within a physical trajectory before comparing methods."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from geometry import ROOT,ROLES

def run():
    geometry=[]
    for role in ROLES:
        d=pd.read_csv(ROOT/f'decomposition_{role}.csv.gz')
        cols=['mse','direction','radial','true_fluct','pred_fluct','shift_oracle','gain_oracle','shift_previous','gain_previous','shift_first','gain_first']
        g=d.groupby(['file','re','base'])[cols].mean().reset_index()
        geometry.append(g.assign(split=role))
    g=pd.concat(geometry)
    g.to_csv(ROOT/'geometry_trajectory.csv',index=False)
    raw=g.query('base=="b"').set_index(['split','file'])
    ledger=[]
    for base in ('direct','simple'):
        c=g[g.base==base].set_index(['split','file']).loc[raw.index]
        for kind in ('gain','shift'):
            best=kind+'_oracle'
            recoverable=(raw.mse-raw[best])-(c.mse-c[best])
            rest=raw[best]-c[best]
            assert np.allclose(recoverable+rest,raw.mse-c.mse)
            ledger.append(pd.DataFrame(dict(base=base,kind=kind,raw=raw.mse,net=raw.mse-c.mse,
                                              recoverable_decrease=recoverable,remainder_decrease=rest)).reset_index())
    pd.concat(ledger).to_csv(ROOT/'baseline_ledger.csv',index=False)
    prob=[]
    for path in sorted((ROOT/'probe').glob('*.csv.gz')):
        mode,base,arm=path.name[:-7].rsplit('_',2)
        x=pd.read_csv(path).groupby(['file','re','split']).mean(numeric_only=True).drop(columns=['origin','lead'])
        prob.append(x.assign(mode=mode,base=base,arm=arm).reset_index())
    pd.concat(prob).to_csv(ROOT/'probe_trajectory.csv',index=False)
    w=pd.read_csv(ROOT/'method/windows.csv.gz')
    group=w.groupby(['split','file','re','arm','seed']).mean(numeric_only=True).reset_index().drop(columns='origin')
    group.to_csv(ROOT/'method_trajectory_seed.csv',index=False)
    avg=group.groupby(['split','file','arm']).mean(numeric_only=True).reset_index()
    avg.groupby(['split','arm']).mean(numeric_only=True).to_csv(ROOT/'method_means.csv')
    paired=[]
    for role,t in avg.groupby('split'):
        for arm in ('shift','gain','add','shift_misaligned'):
            for ref in ['b','simple','direct','add','gain','shift_misaligned','shift_reverse']:
                if arm==ref:continue
                a=t[t.arm==arm].set_index('file').sort_index()
                b=t[t.arm==ref].set_index('file').loc[a.index]
                draws=np.random.default_rng(381).integers(len(a),size=(5000,len(a)))
                for metric in ['mse','mean_field','within','lag1','lag4','first','early','late','spatial_x_difference_mse']:
                    v,u=a[metric].to_numpy(),b[metric].to_numpy()
                    interval=np.percentile(100*(1-v[draws].mean(1)/u[draws].mean(1)),[2.5,97.5])
                    paired.append(dict(split=role,arm=arm,ref=ref,metric=metric,mse_reduction_pct=100*(1-v.mean()/u.mean()),
                                       lo=interval[0],hi=interval[1],files=len(a),better=sum(v<u)))
    pd.DataFrame(paired).to_csv(ROOT/'paired.csv',index=False)
    f=pd.read_csv(ROOT/'method/frames.csv.gz').groupby(['split','file','arm','lead']).mse.mean().groupby(['split','arm','lead']).mean()
    f.to_csv(ROOT/'leads.csv')
    for role in ROLES[1:]:
        table=f.loc[role].unstack(0)
        fig,ax=plt.subplots(figsize=(10,4))
        for arm in ['b','simple','direct','shift','gain','add']:
            ax.plot(table.index,100*(1-table[arm]/table.b),'o-',ms=2,label=arm)
        ax.set(xlabel='Physical forecast frame',ylabel='MSE reduction vs Native (%)',title=role,xticks=[1,5,10,15,20])
        ax.grid(alpha=.2)
        ax.legend(ncol=3)
        fig.tight_layout()
        fig.savefig(ROOT/f'leads_{role}.png',dpi=150)
        plt.close(fig)
        fig,ax=plt.subplots(figsize=(10,4))
        for arm in ['b','simple','direct','shift','gain','add']:
            ax.plot(table.index,table[arm],'o-',ms=2,label=arm)
        ax.set(xlabel='Physical forecast frame',ylabel='Physical MSE',title=role,xticks=[1,5,10,15,20])
        ax.grid(alpha=.2)
        ax.legend(ncol=3)
        fig.tight_layout()
        fig.savefig(ROOT/f'mse_{role}.png',dpi=150)
        plt.close(fig)
if __name__=='__main__':run()
