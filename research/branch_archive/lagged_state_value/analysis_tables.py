"""Pair original trajectories; folds and seeds are repeated computations."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from experiment import ROOT

def main():
    wins,frames=[],[]
    for folder in sorted((ROOT/'scores').iterdir()):
        kind,fold,seed=folder.name.split('_')
        meta=dict(kind=kind,fold=int(fold),seed=int(seed))
        windows=pd.read_csv(folder/'windows.csv.gz')
        wins.append(windows.assign(**meta))
        f=pd.read_csv(folder/'frames.csv.gz')
        beta=pd.read_csv(folder/'selection.csv').query('selected')[['arm','beta']]
        f=f.merge(beta,on='arm',validate='many_to_one')
        f['calibrated_mse']=f.mse+f.alignment-f.energy-f.beta*f.alignment+f.beta**2*f.energy
        frames.append(f.assign(**meta))
    windows=pd.concat(wins)
    data=pd.concat(frames)
    key=['kind','split','file','re','arm','seed','fold']
    curves=data.groupby(key+['lead'])[['mse','alignment','energy','calibrated_mse']].mean().reset_index()
    bytraj=windows.groupby(key)[['mse2_20','mse','first','early','late','within','lag1','lag4','fluct_corr','mean_field']].mean()
    bytraj=bytraj.join(curves.query('lead>=2').groupby(key)[['alignment','energy','calibrated_mse']].mean())
    bytraj.to_csv(ROOT/'trajectory.csv.gz')
    bytraj=bytraj.reset_index()
    both=bytraj.groupby(['kind','split','file','arm']).mean(numeric_only=True)
    out=[]
    for (kind,split),g in both.groupby(level=['kind','split']):
        for metric in ['mse2_20','mse','calibrated_mse','late','within','lag1','lag4']:
            table=g[metric].unstack('arm')
            indices=np.random.default_rng(431).integers(len(table),size=(5000,len(table)))
            for arm,ref in [('fir_prev','A'),('k1_prev','fir_prev'),('k1_prev','A'),('k1_same','k1_prev'),
                    ('k1_same','fir_same'),('k1_prev','encoder_prev'),('k1_delta','k1_prev'),
                    ('k4_prev','fir_prev'),('k4_last4','fir_last4'),('k4_full4','fir_full4')]:
                if arm not in table: continue
                # k4 was trained only for seed 42. Pair that exact seed for both arms.
                if arm.startswith('k4'):
                    sub=bytraj.query('kind==@kind and split==@split and seed==42').groupby(['file','arm'])[metric].mean().unstack()
                else:sub=table
                a,b=sub[arm].to_numpy(),sub[ref].to_numpy()
                gains=100*(1-a[indices].mean(1)/b[indices].mean(1))
                lo,hi=np.percentile(gains,[2.5,97.5])
                out.append(dict(kind=kind,split=split,metric=metric,arm=arm,ref=ref,gain=100*(1-a.mean()/b.mean()),
                                lo=lo,hi=hi,better=sum(a<b),files=len(a)))
    pd.DataFrame(out).to_csv(ROOT/'paired.csv',index=False)
    means=curves.groupby(['kind','split','arm','lead'])[['mse','alignment','energy','calibrated_mse']].mean()
    means.to_csv(ROOT/'curves.csv')
    for kind in ['cross','prefix']:
        if kind not in means.index.get_level_values('kind'):continue
        fig,axes=plt.subplots(1,3,figsize=(12,4.8),sharex=True)
        for ax,role in zip(axes,['source_selection','development','historical']):
            v=means.loc[kind,role].mse.unstack(0)
            for arm in ['A','fir_prev','k1_prev','k1_same','k1_delta']:
                ax.plot(v.index,100*(1-v[arm]/v.A),'o-',ms=2,label=arm)
            ax.set(title=role,xlabel='Physical frame',xticks=[1,5,10,15,20])
            ax.grid(alpha=.25)
        axes[0].set_ylabel('MSE reduction vs current-only (%)')
        axes[-1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(ROOT/f'{kind}_leads.png',dpi=140)
        plt.close(fig)
if __name__=='__main__':
    main()
