"""Plot all observed leads with equal weight per held file and seed, at exactly 5:2."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
LABELS={'native':'Native','simple':'SimpleRes','strong':'Strong direct','biv':'Variance-weighted direct','empirical':'Inverse measured error',
        'learned_risk':'Learned history','no_backtest':'History without measured errors','ortho':'Signed coordinates','sparse':'Sparse blend','global':'Global reference weighting'}

def run(phase,unique=False):
    suff='registered'
    x=pd.read_csv(ROOT/f'{phase}_{suff}_leads.csv.gz')
    other=ROOT/f'{phase}_direction_leads.csv.gz'
    if other.exists():
        extra=pd.read_csv(other)
        x=pd.concat([x,extra[extra.arm.str.match(r'^(ortho|sparse)_')]])
    globe=ROOT/f'{phase}_global_leads.csv.gz'
    if globe.exists():
        extra=pd.read_csv(globe)
        x=pd.concat([x,extra[extra.arm.str.match(r'^full_')].assign(arm='global')])
    if unique:
        ids=pd.read_csv(ROOT/'field_file_lineage.csv')
        x=x.merge(ids[(ids.phase==phase)&ids.unique_content_in_sequence][['split','file']],on=['split','file'],validate='many_to_one')
    suffix='content_unique' if unique else 'mechanism'
    x['method']=x.arm.str.replace(r'_\d+$','',regex=True)
    x=x[x.method.isin(LABELS)]
    line=x.groupby(['split','method','lead','file']).mse.mean().groupby(['split','method','lead']).mean().unstack('method')
    line.to_csv(ROOT/f'{phase}_{suffix}_curves.csv')
    for dom,g in line.groupby(level=0):
        g=g.droplevel(0)
        assert list(g.index)==list(range(1,21)) and g.notna().all().all()
        for measure in ['mse','gain']:
            fig,ax=plt.subplots(figsize=(12.5,5),layout='constrained')
            values=g if measure=='mse' else 100*(1-g.div(g.native,axis=0))
            for arm in LABELS:
                if arm in values: ax.plot(g.index,values[arm],label=LABELS[arm],linewidth=1.7)
            ax.set(xlim=(1,20),xticks=[1,4,8,12,16,20],xlabel='Forecast lead (frames)',
                   ylabel='Physical velocity MSE' if measure=='mse' else 'MSE reduction vs Native (%)',title=dom.replace('_',' ').capitalize())
            ax.grid(axis='y',alpha=.2)
            ax.legend(ncol=3,fontsize=8,loc='best')
            fig.savefig(ROOT/f'{phase}_{dom}_{suffix}_{measure}.png',dpi=120)
            plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase');p.add_argument('--unique',action='store_true');args=p.parse_args();run(args.phase,args.unique)
