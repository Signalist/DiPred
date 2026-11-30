"""Compact decision figure for the primary backbone, frozen comparisons, and absolute forecast skill."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .io_data import RESULTS,ROOT

DOMS=['cylinder','controlled_cylinder','foil','shang']
NAMES=['Stationary cylinder','Forced cylinder','Airfoil','Independent flume']
COLORS=['#17686f','#b95732','#70548b','#58636b']


def figure():
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':9})
    pairs=pd.read_csv(RESULTS/'comparisons.csv.gz')
    q=pairs.query("system=='fno_cylinder' and scope=='average' and metric=='mse'")
    fig,axes=plt.subplots(2,2,figsize=(11.5,7.2),constrained_layout=True)
    ax=axes[0,0]
    for i,(d,c) in enumerate(zip(DOMS,COLORS)):
        z=q.query("domain==@d and span=='mean200' and arm=='center' and reference=='native'").iloc[0]
        ax.plot(z.effect,i,'o',color=c)
        if z.n>1:
            ax.plot([z.sim_low,z.sim_high],[i,i],color=c,lw=1.8)
    ax.set(yticks=range(4),yticklabels=NAMES,xlabel='Reduction in native FNO MSE (%)',title='A   Center correction, first 200 frames')
    ax.invert_yaxis();ax.axvline(0,c='0.5',lw=.7)
    ax=axes[0,1]
    marks=[('first20','1–20','o'),('mean200','1–200','s'),('tail200','161–200','D')]
    for i,(d,c) in enumerate(zip(DOMS,COLORS)):
        for j,(sp,lab,mark) in enumerate(marks):
            z=q.query("domain==@d and span==@sp and arm=='plus' and reference=='minus'").iloc[0]
            at=i+(j-1)*.18
            if z.n>1:
                ax.plot([z.sim_low,z.sim_high],[at,at],color=c,lw=.9)
            ax.plot(z.effect,at,mark,color=c,ms=4,label=lab if i==0 else None)
    ax.set(yticks=range(4),yticklabels=NAMES,xlabel='Reduction in MSE vs sign reversal (%)',title='B   Direction at three horizons')
    ax.invert_yaxis();ax.axvline(0,c='0.5',lw=.7);ax.legend(frameon=False,fontsize=8,ncol=3)
    ax=axes[1,0]
    zz=pd.read_csv(RESULTS/'backbone_contrasts.csv')
    for i,(d,c) in enumerate(zip(DOMS,COLORS)):
        z=zz[(zz.domain==d)&(zz.span=='mean200')&(zz.left=='legacy_fno')].iloc[0]
        ax.plot(z.difference_pp,i,'o',color=c)
        if z.n>1:ax.plot([z.low95,z.high95],[i,i],lw=1.7,color=c)
    ax.set(yticks=range(4),yticklabels=NAMES,xlabel='FNO minus DiPred direction effect (percentage points)',title='C   Change backbone, hold original corrector fixed')
    ax.invert_yaxis();ax.axvline(0,c='0.5',lw=.7)
    ax=axes[1,1]
    study='controlled_cylinder'
    pieces=[]
    for seed in [7,42,109]:
        raw=pd.read_csv(RESULTS/f'windows_{study}_fno_cylinder_{seed}.csv.gz')
        pieces.append(raw[raw.arm.isin(['native','center','plus','prefix_mean'])])
    v=pd.concat(pieces).groupby(['first','arm','re','file']).mse.mean().groupby(['first','arm','re']).mean().groupby(['first','arm']).mean().unstack()
    for name,c,style,lab in [('native','#395d86','-','Native FNO'),('center','#17686f','-','Center'),('plus','#b95732','--','Center + direction')]:
        ax.plot(v.index+9.5,v[name]/v.prefix_mean,color=c,ls=style,lw=1.5,label=lab)
    ax.axhline(1,c='0.55',lw=1,ls=':',label='Initial mean')
    ax.set(xlabel='Forecast lead (frames)',ylabel='Window MSE / initial-mean MSE',title='D   Forced-cylinder trajectories through 800 frames')
    ax.legend(frameon=False,fontsize=8)
    for a in axes.flat:
        a.grid(axis='x',lw=.5,alpha=.20)
    fig.savefig(ROOT/'cross_backbone.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    figure()
