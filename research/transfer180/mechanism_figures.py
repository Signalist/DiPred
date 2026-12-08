"""Show every intervention position and every mature update using physical archive comparisons."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from .common import *

def run():
    out=RESULTS/'figures';out.mkdir(exist_ok=True)
    lock=load(HERE/'protocol/deploy.json')
    a=pd.read_csv(RESULTS/'A/cancel-summary.csv')
    a=a[(a.arm==lock['A']['examined'])&(a.domain=='primary')]
    fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
    for key,title in [('current','Current block'),('future','All subsequent blocks')]:
        f=a[a.horizon==key].sort_values('cut')
        ax.errorbar(f.cut+1,f.gain,yerr=[(f.gain-f.low).clip(lower=0),(f.high-f.gain).clip(lower=0)],
                    label=title,marker='o',capsize=2,lw=1.2)
    ax.axhline(0,color='#777',lw=.7);ax.set_xticks(range(1,10));ax.set_xlabel('Window where the correction is applied or cancelled')
    ax.set_ylabel('MSE reduction from applying it (%)');ax.legend(frameon=False)
    fig.savefig(out/'A-intervention.png',dpi=120);plt.close(fig)
    b=pd.read_csv(RESULTS/'B/update-summary.csv')
    b=b[(b.arm==lock['B']['examined'])&(b.domain=='primary')&(b.k!='all')].copy();b['k']=b.k.astype(int)
    fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
    for code,title in [('support refit','Fit on revealed support'),('latest update at next query','Increment vs previous online weights'),
                       ('cumulative vs offline','Cumulative vs offline weights')]:
        f=b[b.contrast==code].sort_values('k')
        ax.plot(f.k+1,f.gain,'o-',label=title,lw=1.5)
    ax.axhline(0,color='#777',lw=.7);ax.set_xticks(range(1,10))
    ax.set_xlabel('Support or query block in the online sequence');ax.set_ylabel('MSE reduction (%)');ax.legend(frameon=False)
    fig.savefig(out/'B-time-transfer.png',dpi=120);plt.close(fig)

if __name__=='__main__':run()
