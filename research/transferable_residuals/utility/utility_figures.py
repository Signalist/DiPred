"""File- and condition-equal true 20-frame curves; no interpolation between omitted leads."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
ROOT=Path(__file__).resolve().parent


def main():
    g=pd.concat(pd.read_csv(f) for f in sorted(ROOT.glob('utility_global_*_frames.csv.gz')))
    g=g[(g.role=='source_selection')&(g['mode']=='wide') & g.arm.isin(['evolution','kinematic','wide'])]
    h=pd.read_csv(ROOT/'utility_frames.csv.gz');h=h[h.arm.isin(['strong','native','direct'])]
    df=pd.concat([g,h],ignore_index=True)
    by=df.groupby(['arm','frame','re','file']).mse.mean().groupby(['arm','frame','re']).mean().groupby(['arm','frame']).mean().reset_index()
    native=by[by.arm=='native'].set_index('frame').mse
    by['native_reduction_pct']=100*(1-by.mse/by.frame.map(native))
    by.to_csv(ROOT/'utility_leads.csv',index=False)
    names={'native':('Native','#736c68'),'strong':('Strong direct','#935c46'),'wide':('Wide paired flow','#43558b'),
           'direct':('Matched dense head','#928532'),'kinematic':('Kinematic defect','#55928c'),'evolution':('Learned defect','#b32842')}
    for name,unit in [('mse','Physical MSE'),('native_reduction_pct','MSE reduction vs Native (%)')]:
        fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
        for arm,(label,color) in names.items():
            s=by[by.arm==arm];ax.plot(s.frame,s[name],label=label,color=color,marker='.',linewidth=1.3)
        ax.set(xlabel='Forecast frame',ylabel=unit,xlim=(1,20))
        ax.set_xticks([1,4,8,12,16,20]);ax.grid(alpha=.2)
        ax.legend(fontsize=7,ncol=3,frameon=False)
        fig.savefig(ROOT/f'utility_{name}_leads.png',dpi=150);plt.close(fig)


if __name__=='__main__':main()
