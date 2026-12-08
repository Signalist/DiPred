"""Multipage 5:2 figures for each sealed method and every real publication position."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd
from .common import *

def run():
    for task,s in load(HERE/'protocol/deploy.json').items():
        for axis in (['position'] if task=='A' else ['position','lead']):
            path=RESULTS/task
            data=pd.read_csv(path/(axis+'.csv')).pivot(index=['domain',axis],columns='arm',values='issued')
            ref=s['reference']
            label=('Lead from initial H20' if task=='A' else ('Online publication position' if axis=='position' else 'Local lead from observed H20'))
            with PdfPages(path/(axis+'-all-methods.pdf')) as pdf:
                for n in s['arms']:
                    for denom in [None,'native',ref]:
                        y=data[n] if denom is None else 100*(1-data[n]/data[denom])
                        fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
                        series=y.unstack('domain')
                        ax.plot(series.index,series[list(DOMAINS)].mean(axis=1),label='Three-domain mean',c='black',lw=1.9)
                        for domain in series:
                            ax.plot(series.index,series[domain],label=domain,lw=1,ls='--' if domain not in DOMAINS else '-')
                        ax.set_xlim(1,series.index.max());ax.set_xticks([1]+(list(range(20,181,20)) if axis=='position' else [5,10,15,20]))
                        ax.set_xlabel(label);ax.set_ylabel('Physical u/v MSE' if denom is None else 'Reduction vs '+denom+' (%)')
                        ax.set_title(task+'   '+n,loc='left');ax.legend(frameon=False,fontsize=8,ncol=3)
                        ax.grid(axis='y',alpha=.2);pdf.savefig(fig);plt.close(fig)

if __name__=='__main__':run()

