"""Aggregate dense seed replications and frozen BIV frame curves by original trajectory."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent


def main():
    p=pd.concat(pd.read_csv(f) for f in sorted(ROOT.glob('utility_dense_*_windows.csv.gz')))
    cols=['mse','dynamic','mean','negative_cost','positive_gain','harmful_window','lag1','lag4']
    files=p.groupby(['arm','seed','re','file'])[cols].mean().reset_index()
    files.to_csv(ROOT/'utility_dense_files.csv',index=False)
    files.groupby(['arm','seed','re'])[cols].mean().groupby(['arm','seed']).mean().to_csv(ROOT/'utility_dense_scores.csv')
    df=files.groupby(['arm','re','file'])[cols].mean().reset_index()
    pairs=[]
    for col in cols[:5]:
        a=df.pivot(index=['re','file'],columns='arm',values=col);rr=a.index.get_level_values(0)
        rng=np.random.default_rng(6314);inds=np.stack([rng.choice(np.flatnonzero(rr==k),(8000,sum(rr==k)),replace=True) for k in sorted(set(rr))],1)
        v,b=a.defdirect.values,a.kindirect.values
        g=100*(1-v[inds].mean((1,2))/b[inds].mean((1,2)).clip(1e-18))
        pairs.append(dict(metric=col,learned=v.mean(),kinematic=b.mean(),gain=100*(1-v.mean()/b.mean()),lo=np.quantile(g,.025),hi=np.quantile(g,.975),files=len(v)))
    pd.DataFrame(pairs).to_csv(ROOT/'utility_dense_pairs.csv',index=False)
    q=pd.read_csv(ROOT/'utility_anchored_frames.csv.gz');q=q[q.role=='source_selection']
    base=pd.read_csv(ROOT/'utility_frames.csv.gz');base=base[base.arm.isin(['native','strong'])]
    original=pd.concat([pd.read_csv(f) for f in sorted(ROOT.glob('utility_biv_*_frames.csv.gz'))]);original=original[original.arm=='evolution'].assign(arm='six coefficients')
    a=pd.concat([q,base,original])
    s=a.groupby(['arm','frame','re','file']).mse.mean().groupby(['arm','frame','re']).mean().groupby(['arm','frame']).mean().reset_index()
    pivot=s[s.arm=='native'].set_index('frame').mse;s['native_gain']=100*(1-s.mse/s.frame.map(pivot));s.to_csv(ROOT/'utility_biv_leads.csv',index=False)
    names={'native':('Native','#777777'),'biv':('BIV','#3a4785'),'linear':('Linear dynamics','#73a79b'),
           'kinematic':('Kinematic','#c18f42'),'six coefficients':('Six coefficients','#ab7791'),'evolution':('BIV + anchored defect','#bc373d')}
    for c,title in [('mse','Physical MSE'),('native_gain','MSE reduction vs Native (%)')]:
        fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
        for name,(label,color) in names.items():
            g=s[s.arm==name];ax.plot(g.frame,g[c],'.-',label=label,color=color,linewidth=1.2)
        ax.set(xlabel='Forecast frame',ylabel=title,xlim=(1,20));ax.set_xticks([1,4,8,12,16,20]);ax.grid(alpha=.15);ax.legend(ncol=3,fontsize=7,frameon=False)
        fig.savefig(ROOT/f'utility_biv_{c}_leads.png',dpi=150);plt.close(fig)


if __name__=='__main__':main()
