"""Plots distinguish matched physical-field forecasts from oracle-only diagnostics."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .data import OUT


def main():
    roles=['locked12','historical22','cylinder7']
    fig,axes=plt.subplots(1,3,figsize=(13.2,3.8),constrained_layout=True)
    x=np.arange(3)
    ax=axes[0]
    for j,(source,label) in enumerate([('available_history','A issued history'),('measured_history','True history (A oracle)')]):
        values=[]
        for role in roles:
            d=pd.read_csv(OUT/f'delay-diagnostic-{role}-A.csv.gz')
            s=d[(d.block>1)&(d.kind=='physical')&(d.source==source)].groupby('file')[['mse','zero_mse']].mean().mean()
            values.append(100*(1-s.mse/s.zero_mse))
        ax.bar(x+(j-.5)*.36,values,.34,label=label)
    ax.set_xticks(x,roles,rotation=15)
    ax.set_ylabel('Dynamic MSE reduction vs zero (%)')
    ax.set_title('Frozen 20-frame field encoder')
    ax.axhline(0,c='.4',lw=.6)
    ax.legend(fontsize=8)
    ax=axes[1]
    for j,(col,label) in enumerate([('r_step','Carry last residual'),('boundary/R','Boundary fit'),('native','Zero residual')]):
        vals=[]
        for role in roles:
            s=pd.read_csv(OUT/f'reset-{role}-B.csv.gz').query('clock=="boundary"').groupby('file')[col].mean().mean()
            vals.append(s*1e6)
        ax.bar(x+(j-1)*.25,vals,.24,label=label)
    ax.set_yscale('log')
    ax.set_xticks(x,roles,rotation=15)
    ax.set_ylabel('Pooled next-frame MSE × 10⁶ (log)')
    ax.set_title('LTTTA publication boundaries')
    ax.legend(fontsize=8)
    ax=axes[2]
    for proto in ('A','B'):
        d=pd.read_csv(OUT/f'parameter-grad-{proto}.csv.gz')
        for kind,ls in [('physical','-'),('residual','--')]:
            curve=d[d.constraint==kind].groupby(['step','file']).mse_change.mean().groupby('step').mean()
            ax.plot(curve.index,curve*1e6,marker='o',linestyle=ls,label=proto+' '+kind)
    ax.set_xscale('log')
    ax.set_yscale('symlog',linthresh=.01)
    ax.axhline(0,c='.4',lw=.6)
    ax.set_xlabel('Induced RMS step (velocity units)')
    ax.set_ylabel('Future MSE change × 10⁶')
    ax.set_title('Source readout-gradient steps')
    ax.legend(fontsize=8)
    fig.savefig(OUT/'mechanisms.png',dpi=180)
    plt.close(fig)

if __name__=='__main__':
    main()
