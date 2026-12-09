"""Standalone results figure, generated from file-paired field scores."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .summarize import A,B,OUT,ROLES

def make():
    c=pd.read_csv(OUT/'contrasts.csv')
    fig,ax=plt.subplots(2,2,figsize=(11,7.7),layout='constrained')
    colors=['#1e6685','#b55525','#317857']
    for axis,k in zip(ax[0],('dynamic','tail')):
        base=json.loads((OUT/'source-corr.json').read_text())[k]
        for regime,color in zip(('offline','stop','full'),colors):
            curves=[]
            for seed in (42,7,109):
                spec=json.loads((OUT/f'A-corr-direct-{regime}-s{seed}-n144-h2-allfit.json').read_text())
                curves.append([v[k]*1e6 for v in spec['curves']])
                ticks=[v['update'] for v in spec['curves']]
            axis.plot(ticks,np.mean(curves,axis=0),'o-',c=color,label=regime)
            axis.fill_between(ticks,np.min(curves,axis=0),np.max(curves,axis=0),alpha=.12,color=color)
        axis.axhline(base*1e6,color='.35',ls='--',lw=1,label='CORR')
        axis.set(title=f'A   Source {k} MSE',xlabel='Training updates',ylabel='Velocity MSE × 10⁶',xticks=ticks)
        axis.legend(frameon=False,ncol=2,fontsize=8)
    x=np.arange(len(ROLES))
    for axis,reference in zip(ax[1],('old/CL-7','old/shared')):
        for i,k in enumerate(('dynamic','tail')):
            t=c[(c.candidate==B)&(c.reference==reference)&(c.metric==k)].set_index('role').loc[ROLES]
            axis.errorbar(x+(i-.5)*.17,t.gain_pct,yerr=[t.gain_pct-t.lo95,t.hi95-t.gain_pct],
                          fmt='o',color=colors[i],capsize=3,label=k)
        axis.axhline(0,color='.45',lw=1)
        axis.axhline(3,color='.4',ls=':',lw=1)
        name='CL-7' if reference=='old/CL-7' else 'eight-coefficient incumbent'
        axis.set(title=f'B   CL-7 + offset vs {name}',ylabel='Error reduction (%)',xticks=x,
                 xticklabels=['Source','Wing 12','Wing 22','Cylinder 7','Cylinder 26'])
        axis.tick_params(axis='x',labelrotation=16)
        axis.legend(frameon=False)
    for a in ax.flat:
        a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.15)
    fig.savefig(OUT/'closed-loop-results.png',dpi=160)
    plt.close(fig)

if __name__=='__main__':make()
