"""Physical source and development trajectories on all twenty true leads."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

HERE=Path(__file__).resolve().parent
DISPLAY={'native':'Native DiPred','simple_refit':'SimpleRes refit','shared':'Signed matching','pool':'Pooled support',
         'no_error':'No backtest error','history':'History-only refit','blend':'Learned candidate combination',
         'strong_direct':'Strong direct','ridge':'Ordinary ridge'}
REGISTERS=['source_selection','sim_validation','valid','well_confirmation','well_replication','seoul','convection']

def render(t, labels, stem):
    assert list(t.index)==list(range(1,21))
    assert t[list(labels)].notna().all().all()
    for metric,a in [('mse',t),('correction',100*(1-t.div(t.native,axis=0)))]:
        fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
        for key,label in labels.items():
            ax.plot(a.index,a[key],label=label,lw=1.6,marker='o',ms=2.5)
        ax.set(xlabel='Forecast lead (frames)',
               ylabel='Physical velocity MSE' if metric=='mse' else 'MSE reduction relative to Native (%)',
               xticks=[1,4,8,12,16,20],xlim=(.8,20.2))
        ax.grid(axis='y',alpha=.22)
        ax.legend(fontsize=7,ncol=2,frameon=False)
        fig.savefig(stem.with_name(f'{stem.name}_{metric}.png'),dpi=150)
        plt.close(fig)

def run():
    raw=pd.read_csv(HERE/'physical_leads.csv.gz',usecols=['role','domain','file','lead','arm','mse'])
    existing=pd.read_csv(HERE.parent/'spatial_evaluation/lead_scores_base1200.csv.gz')
    existing=existing[existing.scope.eq('registered')]
    outputs=[]
    plot=HERE/'figures';plot.mkdir(exist_ok=True)
    new=raw.groupby(['role','domain','file','lead','arm']).mse.mean().groupby(level=['role','domain','lead','arm']).mean()
    old=existing[existing.arm.isin(['native','simple_refit','ridge','strong_direct'])].set_index(['role','domain','lead','arm']).mse
    for (role,domain),d in new.groupby(level=['role','domain']):
        if role not in REGISTERS:
            continue
        prior=old[(old.index.get_level_values('role')==role)&(old.index.get_level_values('domain')==domain)]
        t=pd.concat([d,prior]).reset_index().pivot(index='lead',columns='arm',values='mse')
        render(t,DISPLAY,plot/(role+'_'+domain))
        outputs.append(t.reset_index().melt(id_vars='lead',value_name='mse').assign(role=role,domain=domain))
    pd.concat(outputs,ignore_index=True).to_csv(HERE/'curves.csv',index=False)

if __name__=='__main__':run()
