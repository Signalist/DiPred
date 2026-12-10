import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from geometry import ROOT,ROLES

def main():
    folder=ROOT/'rollout200'
    origins=pd.read_csv(folder/'origins.csv.gz')
    windows=pd.read_csv(folder/'windows.csv.gz')
    lead=pd.read_csv(folder/'frames.csv.gz')
    rows=origins.groupby(['split','file','arm','seed']).mean(numeric_only=True).reset_index()
    rows.to_csv(folder/'trajectory_seed.csv',index=False)
    averaged=rows.groupby(['split','file','arm']).mean(numeric_only=True)
    averaged.groupby(['split','arm']).mean().to_csv(folder/'means.csv')
    pairs=[]
    for role in ROLES[1:]:
        frame=averaged.loc[role]
        for metric in ['mse','later_mse','last_window','within','lag1','lag4']:
            val=frame[metric].unstack()
            idx=np.random.default_rng(381).integers(len(val),size=(5000,len(val)))
            for arm in ('shift','gain','add','direct'):
                for ref in ('native','simple','direct','gain','add'):
                    if arm==ref:continue
                    a,b=val[arm].to_numpy(),val[ref].to_numpy()
                    lo,hi=np.percentile(100*(1-a[idx].mean(1)/b[idx].mean(1)),[2.5,97.5])
                    pairs.append(dict(split=role,arm=arm,ref=ref,metric=metric,gain=100*(1-a.mean()/b.mean()),
                                      lo=lo,hi=hi,better=sum(a<b),files=len(val)))
    pd.DataFrame(pairs).to_csv(folder/'paired.csv',index=False)
    means=windows.groupby(['split','file','arm','window'])[['mse','local_alignment','local_energy']].mean().groupby(['split','arm','window']).mean().reset_index()
    direct=means.query("arm=='direct'")[['split','window','mse']].rename(columns={'mse':'direct_own_mse'})
    means=means.merge(direct,on=['split','window'])
    means['local_credit']=means.local_alignment-means.local_energy
    means['total_credit']=means.direct_own_mse-means.mse
    means['history_credit']=means.total_credit-means.local_credit
    means.to_csv(folder/'window_means.csv',index=False)
    f=lead.groupby(['split','file','arm','lead']).mse.mean().groupby(['split','arm','lead']).mean()
    f.to_csv(folder/'lead_means.csv')
    for role in ROLES[1:]:
        val=f.loc[role].unstack(0)
        assert list(val.index)==list(range(1,201))
        fig,ax=plt.subplots(figsize=(10,4))
        for arm in ['native','simple','direct','gain','shift','add']:
            ax.plot(val.index,val[arm],lw=1.2,label=arm)
        for j in range(20,200,20):
            ax.axvline(j+.5,color='grey',alpha=.22,lw=.6)
        ax.set(xlabel='Physical forecast frame',ylabel='Physical MSE',title=role)
        ax.legend(ncol=3)
        fig.tight_layout()
        fig.savefig(folder/f'{role}_200.png',dpi=150)
        plt.close(fig)

if __name__=='__main__':main()
