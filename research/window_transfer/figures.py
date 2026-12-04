"""Block reach, true per-frame memory coordinates and complete physical learning curves."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import torch
from .common import *
from .train import restored


@torch.no_grad()
def run():
    a=pd.concat([pd.read_csv(OUT/(s+'-reach.csv')) for s in ('legacy','access')])
    arms=['direct1','single1','dy1','PD','PF','GD','GF']
    fig,axes=plt.subplots(2,len(arms),figsize=(14,4.5),layout='constrained')
    for i,src in enumerate(['current_B','previous_R']):
        for j,arm in enumerate(arms):
            g=a[(a.arm==arm)&(a.input==src)].pivot(index='target',columns='source',values='gradient_rms')
            ax=axes[i,j];ax.imshow(g.values>0,vmin=0,vmax=1,cmap='Blues',origin='lower',extent=(.5,10.5,.5,10.5))
            if not i:ax.set_title(arm)
            if not j:ax.set_ylabel(src+' | target')
            if i:ax.set_xlabel('Source block')
            ax.set(xticks=[1,5,10],yticks=[1,5,10])
    fig.savefig(OUT/'reach.png',dpi=160);plt.close(fig)
    (h,b,y),ids,prev,t=stream('assessment')
    args=inputs(h,b,y,prev,t)
    maps=[]
    for seed in SEEDS:
        m=restored('GF',seed)
        for i in torch.where(prev>=0)[0].split(4):
            hh,bb,mb,mr,valid,clock=(v[i] for v in args)
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                z=m.current(hh,bb)
                _,w=m.read(z,m.source(hh,bb,mb,mr,None),clock,True)
            maps.extend(w.float().cpu().numpy())
    maps=np.stack(maps)
    np.savez_compressed(OUT/'attention.npz',mean=maps.mean(0),sd=maps.std(0))
    fig,ax=plt.subplots(figsize=(6,5),layout='constrained')
    im=ax.imshow(maps.mean(0),origin='lower',extent=(.5,200.5,.5,200.5),aspect='auto',cmap='viridis')
    ax.set(xlabel='Previously revealed source lead q',ylabel='Current forecast lead j',title='GF | mean learned read weight')
    fig.colorbar(im,ax=ax);fig.savefig(OUT/'attention.png',dpi=160);plt.close(fig)
    curves=pd.read_csv(OUT/'curves.csv.gz')
    fits=list(curves.groupby(['arm','seed']))
    with PdfPages(OUT/'fits.pdf') as pdf:
        for off in range(0,len(fits),6):
            fig,axes=plt.subplots(3,2,figsize=(11,10),layout='constrained')
            for ax in axes.flat:ax.set_visible(False)
            for ax,((arm,seed),g) in zip(axes.flat,fits[off:off+6]):
                ax.set_visible(True)
                ax.plot(g.epoch,g.training*1e6,label='Train');ax.plot(g.epoch,g.validation*1e6,label='Validation')
                ax.scatter(g.loc[g.validation.idxmin(),'epoch'],g.validation.min()*1e6,s=13,color='black')
                ax.set(title=f'{arm} | {seed}',xlabel='Complete epoch',ylabel='Physical MSE ×10⁶')
                ax.legend(fontsize=8);ax.grid(alpha=.2)
            pdf.savefig(fig);plt.close(fig)


if __name__=='__main__':setup();run()
