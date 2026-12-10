"""Pair cadence changes on original facilities and write all 20 real lead means."""
import itertools
import math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROLES=('meshgraphnets','ntnu')
METRICS=['mse','mean_field','dynamic','lag1','lag4','target_fluctuation','fluctuation','fluct_corr']
ANCHOR='spatial_history_42_1200'
CANDIDATES=('spatial_signed_42_1200','spatial_none_42_1200','obs_expanded_signed_42_1200',
            'plain_strong_900','native','fforma6','mix_expanded_logit')
DISPLAY={'native':'DiPred','plain_strong_900':'Ordinary neural corrector','fforma6':'History FFORMA',
         ANCHOR:'History-only spatial refit','spatial_signed_42_1200':'Signed image','spatial_none_42_1200':'No image'}


def bootstrap(late_num,early_num,late_ref,early_ref):
    n=len(late_num)
    points=[];weights=[]
    for bars in itertools.combinations(range(2*n-1),n-1):
        count=np.diff((-1,*bars,2*n-1))-1
        points.append(count)
        weights.append(math.factorial(n)/math.prod(math.factorial(int(c)) for c in count)/n**n)
    mass=np.asarray(weights)
    assert abs(mass.sum()-1)<1e-10
    idx=np.asarray(points)
    diff=100*((idx@early_num)/(idx@early_ref)-(idx@late_num)/(idx@late_ref))
    k=np.argsort(diff);prob=np.cumsum(mass[k])
    return [diff[k[np.searchsorted(prob,q)]] for q in (.025,.975)]


def run():
    all_gains=[]
    for role in ROLES:
        data=pd.read_csv(HERE/f'{role}_leads.csv.gz')
        orig=pd.read_csv(HERE/f'{role}_coverage.csv')
        assert len(orig)==48
        idx=['file','boundary','rate']
        assert not data.duplicated(idx+['arm','lead']).any()
        assert data.groupby(idx+['arm']).lead.nunique().eq(20).all()
        joint=orig.groupby(['file','boundary']).keep.all()
        valid=joint[joint].index.to_frame(index=False)
        d=data.merge(valid,on=['file','boundary'],validate='many_to_one')
        assert d.groupby(['file','boundary','arm']).rate.nunique().eq(3).all()
        for measure,label in [('first','lead == 1'),('first5','lead <= 5'),('last5','lead >= 16')]:
            window=d.query(label).groupby(idx+['arm']).mse.mean().rename(measure)
            d=d.join(window,on=idx+['arm'])
        met=METRICS+['first','first5','last5']
        files=d.groupby(['group','file','rate','arm'])[met].mean().reset_index()
        files.to_csv(HERE/f'{role}_files.csv',index=False)
        stats=files.groupby(['rate','arm'])[met].mean()
        stats.to_csv(HERE/f'{role}_absolute.csv')
        leads=d.groupby(['file','rate','arm','lead']).mse.mean().groupby(['rate','arm','lead']).mean().reset_index()
        leads.to_csv(HERE/f'{role}_curves.csv',index=False)
        ranks=files.pivot(index=['group','file'],columns=['rate','arm'],values='mse')
        groups=ranks.groupby('group').sum() if role=='ntnu' else ranks
        for cand in CANDIDATES:
            for ref in (ANCHOR,'fforma6','spatial_none_42_1200'):
                if ref==cand:continue
                links={r:100*(1-ranks[r,cand].mean()/ranks[r,ref].mean()) for r in (1,2,3)}
                for late in (2,3):
                    bounds=bootstrap(*(groups[k].to_numpy() for k in [(late,cand),(1,cand),(late,ref),(1,ref)]))
                    all_gains.append(dict(role=role,candidate=cand,reference=ref,base_rate=1,rate=late,gain_at_1=links[1],gain_at_rate=links[late],
                                          gain_change_pp=links[late]-links[1],lo=bounds[0],hi=bounds[1],
                                          files=len(ranks),clusters=len(groups),paired_boundaries=len(joint[joint])))
        for what in ('mse','correction'):
            fig,axes=plt.subplots(1,3,figsize=(12.5,5),constrained_layout=True,sharey=True)
            for rate,ax in zip((1,2,3),axes):
                t=leads[leads.rate==rate].pivot(index='lead',columns='arm',values='mse')
                assert list(t.index)==list(range(1,21))
                plot=t if what=='mse' else 100*(1-t.div(t.native,axis=0))
                for name,label in DISPLAY.items():
                    ax.plot(plot.index,plot[name],lw=1.2,marker='o',ms=2,label=label)
                ax.set(title=f'Stride {rate}',xlabel='Forecast lead (frames)',xticks=[1,4,8,12,16,20])
                ax.grid(axis='y',alpha=.2)
            axes[0].set_ylabel('Physical velocity MSE' if what=='mse' else 'MSE reduction relative to DiPred (%)')
            axes[-1].legend(fontsize=7,frameon=False)
            fig.savefig(HERE/f'{role}_{what}.png',dpi=128)
            plt.close(fig)
        print(role,len(files.file.unique()),len(valid),len(d),flush=True)
    pd.DataFrame(all_gains).to_csv(HERE/'paired_cadence.csv',index=False)

if __name__=='__main__':
    run()
