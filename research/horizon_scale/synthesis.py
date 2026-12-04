"""Cross-scale displays and two clocks for the completed revealed-label streams."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .data import OUT, CFG, read_json
from .analyze import geometry, meanframe


def scales():
    fig, axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for role, label in [('assessment','Historical development'),('external','Registered external foil')]:
        f=pd.read_csv(OUT/'open'/role/'summary.csv.gz')
        s=f[(f.panel=='full')&(f.band=='all')&(f.arm=='direct')]
        for ax,col,title in zip(axes,['gain','rho','amp'],['Physical MSE reduction (%)','Residual direction cosine','Correction / residual RMS']):
            ax.plot(s.L,s[col],marker='o',label=label)
            ax.set(xscale='log',xticks=CFG['lengths'],xticklabels=CFG['lengths'],xlabel='Forecast steps',ylabel=title)
            ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.savefig(OUT/'scale.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,5,figsize=(16,3.6),layout='constrained')
    selected=read_json(OUT/'selection.json')['lengths']
    for ax,l in zip(axes,CFG['lengths']):
        for directory,label,color in [(OUT/'A'/str(l)/'old','Old 3k','#a15d35'),
                                     (OUT/selected[str(l)]['directory'],'Selected strong','#136385')]:
            for seed in CFG['seeds']:
                rec=read_json(directory/str(seed)/'fit.json')
                c=pd.DataFrame(rec['curve'])
                ax.plot(c.epoch,c.validation*1e6,color=color,alpha=.7,
                        label=label if seed==CFG['seeds'][0] else None)
                best=rec['selected'];ax.scatter(best,1e6*rec['mse'],color=color,s=9)
        ax.set(title='L=%d'%l,xlabel='Full epochs');ax.grid(alpha=.2)
    axes[0].set_ylabel('Validation physical MSE (×10⁻⁶)')
    axes[0].legend(fontsize=8);fig.savefig(OUT/'training.png',dpi=160);plt.close(fig)


def clocks():
    root=OUT/'online/assessment'
    r=pd.read_csv(root/'round.csv.gz')
    s=geometry(meanframe(r,['arm','L','round','physical_time']))
    s['prior_reveals']=s['round']-1
    s['prior_label_frames']=s.prior_reveals*s.L
    s['prior_updates']=s.prior_reveals*s.arm.str.endswith('A1')
    s.to_csv(OUT/'online-clocks.csv',index=False)
    c=pd.read_csv(root/'cost.csv.gz')
    c['updated']=c.arm.str.endswith('A1')
    c['revealed_frames']=c.L
    c.groupby(['file','seed','L','arm'],as_index=False).agg(issues=('k','size'),updates=('updated','sum'),revealed_frames=('revealed_frames','sum'),
            head_ms=('predict_ms','sum'),reveal_ms=('reveal_ms','sum')).to_csv(OUT/'stream-cost.csv.gz',index=False)


if __name__=='__main__':
    scales()
    clocks()
