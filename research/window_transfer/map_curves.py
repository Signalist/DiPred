"""Full-lead physical curves for the spatial-mean diagnostic and its controls."""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .common import L,OUT,SEEDS
from .analyze import geom,reduce
from .score import METRICS


def run(role):
    rows=[]
    for tag in ('GF','map','GF-spatialmean','bias','always','C0','Native'):
        part='supplement' if tag in ('map','GF-spatialmean') else 'scores'
        for seed in SEEDS:
            folder=OUT/part/role/tag
            v=np.load(folder/(str(seed)+'.npz'))['v']
            info=pd.read_csv(folder/(str(seed)+'.csv.gz'))
            for file,g in info.groupby('file'):
                m=pd.DataFrame(v[g.index].mean(0).reshape(2*L,-1),columns=METRICS)
                rows.append(m.assign(file=file,group=g.iloc[0].group,arm=tag,seed=seed,lead=np.tile(np.arange(1,L+1),2),
                                     channel=np.repeat(['u','v'],L)))
    t=pd.concat(rows)
    dest=OUT/'supplement'/role
    geom(reduce(t,['arm','file','seed','channel'])).to_csv(dest/'file-channel.csv.gz',index=False)
    geom(reduce(t,['arm','seed','channel','lead'])).to_csv(dest/'channel-lead.csv.gz',index=False)
    for label,x in [(role,t)]+(list(t.groupby('group')) if role=='long' else []):
        a=geom(reduce(x,['arm','lead']))
        for key,axis in [('mse','Physical MSE'),('gain_native','MSE reduction vs Native (%)')]:
            fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
            for tag,g in a.groupby('arm'):ax.plot(g.lead,g[key],lw=1.2,label=tag)
            ax.set(xlim=(1,L),xlabel='Forecast lead (frames)',ylabel=axis,title=label+' | spatial vs temporal residual')
            ax.legend(ncol=4,fontsize=8);ax.grid(alpha=.2)
            fig.savefig(dest/f'{label}-{key}.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    for role in sys.argv[1:]:run(role)
