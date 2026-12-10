"""Focused 20-lead display of the strongest history and neural comparisons."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

HERE=Path(__file__).resolve().parent
LABELS={'spatial_signed_42_1200':('Spatial with signed images','#1f5ea6'),
        'spatial_none_42_1200':('Spatial without images','#e07828'),
        'spatial_history_42_1200':('History-only spatial refit','#467a43'),
        'plain_strong_900':('Ordinary neural corrector','#87589e'),
        'obs_expanded_signed_42_1200':('Reverse-direction head','#805047')}
def run(role):
    d=pd.read_csv(HERE/f'{role}_curves.csv')
    t=d[d.scope=='registered'].pivot(index='lead',columns='arm',values='mse')
    assert list(t.index)==list(range(1,21))
    fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
    for k,(label,color) in LABELS.items():
        ax.plot(t.index,t[k],label=label,color=color,lw=1.8,marker='o',ms=2.8)
    ax.set(xlabel='Forecast lead (frames)',ylabel='Physical velocity MSE',xlim=(.7,20.3),xticks=[1,4,8,12,16,20])
    ax.grid(axis='y',alpha=.2)
    ax.legend(frameon=False,ncol=2,fontsize=8)
    fig.savefig(HERE/f'{role}_matched_mse.png',dpi=160);plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('roles',nargs='+')
    for role in p.parse_args().roles:run(role)
