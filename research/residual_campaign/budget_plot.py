"""Measured full-lead point curves, averaged over sampler repeats, seeds and original files."""
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from budget_lib import HERE
def main():
    v=pd.read_csv(HERE/'budget_point_leads.csv.gz')
    q=v.groupby(['role','readout','training','file','lead']).mse.mean().groupby(level=[0,1,2,4]).mean().groupby(level=[0,1,3]).mean()
    names={'native':'Native','simple':'SimpleRes','direct':'Strong direct','difference':'Spatial difference',
           'iid':'Flow mean, iid K32','antithetic':'Flow mean, paired K32'}
    colors=['#333333','#9467bd','#2b70a3','#159378','#ce8130','#bb3d43']
    for relative in [False,True]:
        fig,axes=plt.subplots(1,3,figsize=(12.5,5),sharex=True)
        lines=[]
        for ax,(role,title) in zip(axes,[('source_selection','Source selection'),('development','Used development'),('historical','Used historical')]):
            ref=q.loc[role,'native']
            for i,(name,label) in enumerate(names.items()):
                y=q.loc[role,name]
                assert list(y.index)==list(range(1,21))
                l,=ax.plot(y.index,100*(1-y/ref) if relative else y,linewidth=1.8,alpha=.92,color=colors[i],label=label)
                if ax is axes[0]: lines.append(l)
            ax.grid(axis='y',alpha=.22)
            ax.set_xticks([1,5,10,15,20]);ax.set_xlabel('Forecast lead')
            ax.set_title(title,fontsize=11)
            ax.yaxis.set_major_locator(MaxNLocator(6))
            if not relative: ax.ticklabel_format(axis='y',style='sci',scilimits=(-3,-3))
        axes[0].set_ylabel('Physical MSE gain over Native (%)' if relative else 'Physical velocity MSE')
        fig.legend(lines,names.values(),loc='lower center',ncol=3,frameon=False)
        fig.subplots_adjust(left=.08,right=.987,bottom=.24,top=.88,wspace=.28)
        fig.savefig(HERE/('budget_point_gain.png' if relative else 'budget_point_mse.png'),dpi=150)
        plt.close(fig)
if __name__=='__main__':main()
