import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from wave_model import ROOT

def main():
    for task in ('prefix','future'):
        frame=pd.read_csv(ROOT/f'{task}_frames.csv.gz')
        file=frame.groupby(['split','file','arm','lead']).mse.mean()
        means=file.groupby(['split','lead','arm']).mean().unstack()
        for role in ('source_selection','development','historical'):
            curves=means.loc[role]
            for relative in (False,True):
                fig,ax=plt.subplots(figsize=(10,4))
                ref='native' if task=='future' else 'persistence'
                arms=['fixed','global','envelope','local']+(['native','simple','direct'] if task=='future' else ['persistence'])
                for arm in arms:
                    y=100*(1-curves[arm]/curves[ref]) if relative else curves[arm]*1e6
                    ax.plot(curves.index,y,'.-',label=arm)
                ax.set(xlabel='Forecast lead',ylabel=f'MSE reduction vs {ref} (%)' if relative else 'Physical MSE × 10⁶',title=f'{task} · {role}',xlim=(1,curves.index.max()))
                ax.legend(ncol=4,fontsize=8)
                fig.tight_layout()
                fig.savefig(ROOT/f'{task}_{role}_{"gain" if relative else "mse"}.png',dpi=140)
                plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(9,6))
    for ax,task in zip(axes,('prefix','future')):
        case=pd.read_csv(ROOT/f'{task}_case.csv')
        data=case.to_dict('series')
        for key in ('truth','predicted','reference'):
            ax.plot(case.lead,data[key],'.-',label=key)
        ax.fill_between(case.lead.to_numpy(),(case.reference-case.band).to_numpy(),(case.reference+case.band).to_numpy(),color='0.85')
        ax.set(title=f"{task} · {case.file[0]} · origin {case.origin[0]} · (y,x)=({case.y[0]},{case.x[0]})",xlabel='Forecast lead',ylabel='Streamwise velocity')
        ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(ROOT/'crossings.png',dpi=150)
    plt.close(fig)
if __name__=='__main__':
    main()
