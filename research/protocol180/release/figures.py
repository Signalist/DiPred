"""Plot every emitted frame, using equal-weighted domains and complete trajectories."""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from ..paths import HERE, load
from ..train import DOMAINS


def main(task):
    dest=HERE/'results'/task
    lock=load(HERE/'results/outer-lock.json')[task]
    names=list(dict.fromkeys(['native',lock['simple'],lock['reference'],lock['examined']]))
    labels={'native':'Native','simple_open':'SimpleRes, output only','direct_open':'Direct, output only',
            'A2-spectral':'Spectral, output only','simple_online':'SimpleRes + AdamW','patch':'Patch (retained)',
            'B3-spatial-online':'Spectral + online (diagnostic)'}
    for axis in (['position'] if task=='A' else ['position','local_lead']):
        table=pd.read_csv(dest/(axis+'.csv')).pivot(index=['domain',axis],columns='arm',values='issued')
        main=table.loc[table.index.get_level_values('domain').isin(DOMAINS)]
        for metric in ('mse','gain'):
            data=main[names] if metric=='mse' else 100*(1-main[names].div(main.native,axis=0))
            values=data.groupby(axis).mean()
            fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
            for name,color,style in zip(names,['#565b62','#c16618','#007165','#6b39a0'],['-','-','--','-']):
                ax.plot(values.index,values[name],label=labels.get(name,name),color=color,lw=1.65,ls=style)
            ax.set_xlim(1,values.index.max())
            if axis=='position':
                ax.set_xticks([1]+list(range(20,181,20)))
                if task=='B':
                    for boundary in range(20,180,20):
                        ax.axvline(boundary+.5,color='#bbb',lw=.6,zorder=0)
            else:
                ax.set_xticks([1,5,10,15,20])
            ax.set_xlabel('Lead from initial H20 (frames)' if task=='A' else
                          ('Position in the online sequence (frames)' if axis=='position' else 'Lead from latest H20 (frames)'))
            if metric=='gain' and values.to_numpy().min() < -150:
                ax.set_yscale('symlog',linthresh=25)
                lo=values.to_numpy().min();hi=values.to_numpy().max()
                ax.set_yticks([v for v in (-1000,-500,-250,-100,-50,-25,0,25,50,100) if lo<=v<=hi])
                from matplotlib.ticker import ScalarFormatter
                ax.yaxis.set_major_formatter(ScalarFormatter())
                ax.set_ylabel('MSE reduction vs native (%, symlog)')
            else:
                ax.set_ylabel('Physical MSE' if metric=='mse' else 'MSE reduction vs native (%)')
                if metric=='mse':ax.ticklabel_format(axis='y',style='sci',scilimits=(-2,2))
            ax.grid(axis='y',alpha=.19)
            ax.legend(frameon=False,ncol=4,loc='lower center',bbox_to_anchor=(.5,1),fontsize=9)
            fig.savefig(dest/(axis+'-'+metric+'.png'),dpi=120)
            plt.close(fig)


if __name__=='__main__':main(sys.argv[1])
