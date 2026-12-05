"""Plot twenty measured leads, with equal trajectory and optimizer-seed weighting."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT=Path(__file__).resolve().parent
COLORS={'Native':'#555555','SimpleRes':'#62979a','Linear':'#c18232','Strong direct':'#882d58','Wide flow (8 paired)':'#8063a5','Weighted direct':'#1471aa'}


def draw(phase):
    d=pd.read_csv(ROOT/f'{phase}_point.csv.gz')
    d=d[d.reference=='direct'].copy()
    labels={'native':'Native','simple':'SimpleRes','linear':'Linear','centre':'Strong direct'}
    for seed in (42,43,44):
        labels[f'wide8_{seed}']='Wide flow (8 paired)';labels[f'standard_{seed}']='Weighted direct'
    d=d[d.arm.isin(labels)].copy();d['method']=d.arm.map(labels)
    curves=d.groupby(['split','file','method','lead']).mse.mean().groupby(['split','method','lead']).mean().unstack('method')
    assert curves.groupby(level=0).size().eq(20).all()
    curves.to_csv(ROOT/f'{phase}_leads.csv')
    for domain,tab in curves.groupby(level=0):
        tab=tab.droplevel(0)
        for k,label in [('mse','Physical velocity MSE'),('gain','MSE reduction vs Native (%)')]:
            fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
            for method,color in COLORS.items():
                yy=tab[method] if k=='mse' else 100*(1-tab[method]/tab.Native)
                ax.plot(tab.index,yy,color=color,label=method,linewidth=1.9)
            ax.set(xlim=(1,20),xlabel='Forecast lead (frames)',ylabel=label,title=domain.replace('_',' ').capitalize(),xticks=[1,4,8,12,16,20])
            ax.grid(axis='y',alpha=.22);ax.legend(ncol=3,fontsize=8)
            fig.savefig(ROOT/f'{phase}_{domain}_{k}.png',dpi=150);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase');draw(p.parse_args().phase)
