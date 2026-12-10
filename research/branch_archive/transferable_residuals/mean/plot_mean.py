"""Measured source physical leads and held-condition learning curves."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
HERE=Path(__file__).resolve().parent
def main():
    base=pd.read_csv(HERE/'base_leads.csv.gz',dtype={'step':str})
    measured=pd.read_csv(HERE/'mean_leads.csv.gz',dtype={'step':str}).query('model=="standard" and step=="2250"')
    d=pd.concat([base,measured],ignore_index=True)
    series=d.groupby(['model','seed','re','file','lead']).mse.mean().groupby(level=[0,1,2,4]).mean().groupby(level=[0,2,3]).mean()
    labs={'native':'Native','simple':'SimpleRes','strong':'Strong direct','spatial':'Spatial difference',
           'wide_paired32':'Wide flow, paired 32','standard':'Direct, precision loss'}
    for gain in [False,True]:
        fig,axes=plt.subplots(1,3,figsize=(12.5,5))
        lines=[]
        for i,re in enumerate(sorted(d.re.unique())):
            ax=axes[i]
            for lab in labs:
                v=series.loc[lab,re]
                assert len(v)==20
                if gain: v=100*(1-v/series.loc['native',re])
                l,=ax.plot(v.index,v,linewidth=1.7);lines.append(l) if not i else None
            ax.set_title(f'Re {int(re)}');ax.set_xticks([1,5,10,15,20]);ax.set_xlabel('Forecast lead');ax.grid(axis='y',alpha=.2)
            if not gain:ax.ticklabel_format(axis='y',style='sci',scilimits=(-4,-4))
        axes[0].set_ylabel('MSE reduction vs Native (%)' if gain else 'Physical velocity MSE')
        fig.legend(lines,labs.values(),loc='lower center',ncol=3,frameon=False)
        fig.subplots_adjust(left=.08,right=.99,bottom=.24,top=.86,wspace=.25)
        fig.savefig(HERE/('native_rate.png' if gain else 'point_mse.png'),dpi=130)
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,3.2))
    for arm,label in [('physical','Unweighted direct'),('standard','Precision direct'),('joint','Joint, physical center'),
                      ('joint_std','Joint, weighted center'),('biv','BIV direct')]:
        f=HERE/f'{arm}_42_train.csv'
        if f.exists():
            curves=pd.read_csv(f).dropna(subset=['source_ratio'])
            ax.plot(curves.step,100*(1-curves.source_ratio),label=label)
    ax.axhline(0,color='black',linewidth=.65);ax.set_xlabel('Optimizer update');ax.set_ylabel('Equal-condition MSE gain vs v (%)')
    ax.legend(fontsize=8,ncol=2,frameon=False);ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(HERE/'source_budget.png',dpi=130)
if __name__=='__main__':main()
