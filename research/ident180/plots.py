"""Real 180 positions and local leads; include every arm and every observed domain."""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from .common import *

def run(task,stage):
    dest=RESULTS/stage/task;lock=load(HERE/'protocol/seal.json');ref=REF[task]
    chosen=([ref,'native','fit_zero','fit_mean','fit_full',lock['examined'][task]] if task=='A' else
            [ref,'native','frozen','exact','basis_next','prior_next'])
    chosen=list(dict.fromkeys(chosen))
    for axis in (['position','lead'] if task=='B' else ['position']):
        wide=pd.read_csv(dest/(axis+'.csv')).pivot(index=['domain',axis],columns='arm',values='issued')
        doms=[d for d in DOMAINS if d in wide.index.get_level_values('domain')]
        with PdfPages(dest/(axis+'-all.pdf')) as pdf:
            for reference in [None,'native',ref]:
                data=wide if reference is None else 100*(1-wide.div(wide[reference],axis=0))
                avg=data.loc[doms].groupby(axis).mean()
                unit='Physical velocity MSE' if reference is None else 'MSE reduction vs '+reference+' (%)'
                xlabel=('Lead from initial H20' if task=='A' else ('Sequential issue position' if axis=='position' else 'Lead from refreshed H20'))
                suffix='mse' if reference is None else 'vs-'+reference
                def axes():
                    fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
                    ax.set_xlabel(xlabel);ax.set_ylabel(unit);ax.set_xlim(1,len(avg));ax.set_xticks([1]+(list(range(20,181,20)) if axis=='position' else [5,10,15,20]))
                    ax.grid(axis='y',alpha=.22);return fig,ax
                fig,ax=axes()
                for n in chosen:ax.plot(avg.index,avg[n],label=n,lw=1.45)
                ax.legend(frameon=False,ncol=3,fontsize=8,loc='lower center',bbox_to_anchor=(.5,1))
                fig.savefig(dest/(axis+'-'+suffix+'.png'),dpi=120);plt.close(fig)
                for n in lock['arms'][task]:
                    fig,ax=axes();parts=data[n].unstack('domain')
                    ax.plot(avg.index,avg[n],color='black',lw=1.8,label='Panel mean')
                    for d in parts:ax.plot(parts.index,parts[d],label=d,ls='--' if d not in doms else '-',lw=1)
                    ax.set_title(n+'   '+stage,loc='left');ax.legend(frameon=False,ncol=3,fontsize=8)
                    pdf.savefig(fig);plt.close(fig)
if __name__=='__main__':run(*sys.argv[1:])
