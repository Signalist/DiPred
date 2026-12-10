"""Plot each true forecast lead with registered file weighting."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

HERE=Path(__file__).resolve().parent
LEADS=range(1,21)
MODELS={'native':'Native DiPred','simple_refit':'SimpleRes refit','phase':'Learned phase and gain',
        'real':'Matched gain','history':'Matched history','ridge':'Matched ridge','plain_no_update':'Ordinary neural head'}
CASES=[('source_selection','source'),('sim_validation','numerical_cylinder'),('valid','rayleigh_benard'),
       ('valid','shear_flow')]

def run():
    raw=pd.read_csv(HERE/'physical_leads.csv.gz')
    hist=pd.read_csv(HERE.parent/'spatial_evaluation/lead_scores_base1200.csv.gz')
    hist=hist[hist.scope.eq('registered')]
    frames=[]
    for role,domain in CASES:
        a=raw[raw.role.eq(role)&raw.domain.eq(domain)].groupby(['file','lead','arm']).mse.mean().groupby(['lead','arm']).mean()
        b=hist[hist.role.eq(role)&hist.domain.eq(domain)&hist.arm.isin(MODELS)].set_index(['lead','arm']).mse
        d=pd.concat([a,b]).unstack('arm')
        assert set(d.index)==set(LEADS) and d[list(MODELS)].notna().all().all()
        frames.append(d.reset_index().melt(id_vars='lead',value_name='mse').assign(role=role,domain=domain))
        for metric,values in [('mse',d),('correction',100*(1-d.div(d.native,axis=0)))]:
            fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
            for k,l in MODELS.items():
                ax.plot(values.index,values[k],label=l,lw=1.7,marker='o',ms=2.6)
            ax.set(xlabel='Forecast lead (frames)',ylabel='Physical velocity MSE' if metric=='mse' else 'MSE reduction relative to Native (%)',
                   xticks=[1,4,8,12,16,20],xlim=(.7,20.3))
            ax.grid(axis='y',alpha=.2)
            ax.legend(fontsize=7,ncol=2,frameon=False)
            fig.savefig(HERE/f'{domain}_{metric}.png',dpi=160);plt.close(fig)
    pd.concat(frames).to_csv(HERE/'curves.csv',index=False)

if __name__=='__main__':run()
