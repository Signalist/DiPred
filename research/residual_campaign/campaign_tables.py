"""Trajectory-paired evidence tables and physical 20-lead plots."""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent


def paired(a,b):
    p=pd.concat([a.rename('a'),b.rename('b')],axis=1,join='inner').dropna()
    arr=p.to_numpy()
    if len(arr)==0: raise ValueError('no paired trajectories')
    boot=np.random.default_rng(89014).integers(len(arr),size=(5000,len(arr)))
    vals=arr[boot].mean(1)
    gain=100*(1-arr[:,0].mean()/arr[:,1].mean())
    lower,upper=np.quantile(100*(1-vals[:,0]/vals[:,1]),[.025,.975])
    return dict(files=len(p),wins=int((arr[:,0]<arr[:,1]).sum()),candidate=arr[:,0].mean(),
                comparator=arr[:,1].mean(),gain=gain,lo=lower,hi=upper)


def pairs(data,keys,metric,comparisons):
    out=[]
    for labels,g in data.groupby(keys if len(keys)>1 else keys[0]):
        labels=(labels,) if isinstance(labels,str) else labels
        values=g.groupby(['arm','file'])[metric].mean().unstack(0)
        for candidate,comparator in comparisons:
            if candidate in values and comparator in values:
                out.append(dict(zip(keys,labels),arm=candidate,reference_arm=comparator,metric=metric,
                                **paired(values[candidate],values[comparator])))
    return pd.DataFrame(out)


def subsets(d):
    return pd.concat([d.assign(subset='six'),d[d['query']<=3].assign(subset='Q1-3'),
            d[d['query'].between(4,5)].assign(subset='Q4-5'),d[d['query']==6].assign(subset='Q6')])


def studies():
    qs=pd.concat([pd.read_csv(p) for p in sorted(ROOT.glob('objective_*_queries.csv.gz'))])
    keys=['split','subset','seed']
    comp=[('C_joint','C_local'),('C_joint','C_initial'),('C_local','C_initial')]
    byseed=pairs(subsets(qs),keys,'normalized_crps',comp)
    pooled=pairs(subsets(qs),keys[:2],'normalized_crps',comp).assign(seed='mean')
    pd.concat((byseed,pooled)).to_csv(ROOT/'objective_pairs.csv',index=False)
    ts=pd.concat([pd.read_csv(p) for p in ROOT.glob('temporal_*_queries.csv.gz')])
    base=pd.concat([pd.read_csv(p) for p in (ROOT.parent/'conditional_residual_transport').glob('base_*_queries.csv.gz')])
    base=base[(base.members==32)&(base.arm=='separable')]
    pairs(subsets(pd.concat([ts,base])),keys[:2],'normalized_crps',
          [('conditional_time','pooled'),('pooled','rbf'),('conditional_time','separable')]).to_csv(ROOT/'temporal_pairs.csv',index=False)


def transfer():
    q=pd.read_csv(ROOT/'transfer_queries.csv.gz')
    q=q[(q.members==32)|((q.members==0)&(q.arm=='scalar_empirical'))]
    keys=['split','reference','subset']
    comparison=[('corr_w72','separable'),('corr_w72','scalar32'),('corr_w72','scalar_empirical'),
        ('corr_w72','spatial_mean_separable'),('corr_w72','wide_mean_prior'),
        ('corr_w72','joint'),('corr_w72','stochastic_native'),('local_objective','corr_2400'),
        ('joint_objective','local_objective'),('haarscore','pixelscore'),('haarscore','mixed'),('pixelscore','mixed'),
        ('haarscore','scalar32'),('rbf','separable'),('conditional_time','pooled'),('pooled','separable')]
    q0=subsets(q)
    pairs(q0,keys,'normalized_crps',comparison).to_csv(ROOT/'transfer_pairs.csv',index=False)
    q0.groupby(keys+['arm','file'])[['normalized_crps','pin95','width90','cov90']].mean().groupby(keys+['arm']).mean().reset_index().to_csv(ROOT/'transfer_query_summary.csv',index=False)
    f=pd.read_csv(ROOT/'transfer_fields.csv.gz')
    f=f[f.members==32]
    f.groupby(['split','reference','arm','file']).mean(numeric_only=True).groupby(['split','reference','arm']).mean().reset_index().to_csv(ROOT/'transfer_field_summary.csv',index=False)
    p=pd.read_csv(ROOT/'transfer_point.csv.gz')
    point_comp=[('fine_fine_long','reference'),('fine_fine_long','difference'),('fine_fine','fine_physical'),
                ('fine_fine','fine_coarse'),('wide_antithetic','wide_iid'),('wide_antithetic','difference'),
                ('wide_antithetic','reference'),('difference','reference'),('fine_fine_long','simple'),
                ('fine_fine_long','linear')]
    p0=pd.concat([p.assign(segment='all'),p[p.lead==1].assign(segment='first'),p[p.lead<=5].assign(segment='early'),p[p.lead>15].assign(segment='late')])
    keys=['split','reference','segment']
    tbl=pairs(p0,keys,'mse',point_comp)
    for m in ['mean_field','dynamic']:
        tbl=pd.concat([tbl,pairs(p0[p0.segment=='all'],keys,m,point_comp)])
    tbl.to_csv(ROOT/'transfer_point_pairs.csv',index=False)
    d=p[p.reference=='dipred_direct']
    curves=d.groupby(['split','file','arm','lead']).mse.mean().groupby(['split','arm','lead']).mean().rename('mse').reset_index()
    curves.to_csv(ROOT/'transfer_leads.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for split,g in curves.groupby('split'):
        frame=g.pivot(index='lead',columns='arm',values='mse')
        for kind in ['mse','gain']:
            fig,ax=plt.subplots(figsize=(10,4),dpi=150)
            for arm,label in [('native','Native'),('simple','SimpleRes'),('reference','Strong direct'),('difference','Spatial difference'),('fine_fine_long','Fine features'),('wide_antithetic','Flow, paired noise')]:
                series=frame[arm] if kind=='mse' else 100*(1-frame[arm]/frame.native)
                ax.plot(frame.index,series,label=label,marker='.',lw=1.4)
            ax.set(xlabel='Forecast frame',ylabel='Physical velocity MSE' if kind=='mse' else 'MSE reduction relative to native (%)',
                   xticks=[1,4,8,12,16,20],title=split.replace('_',' ').capitalize())
            ax.legend(fontsize=8,ncol=3);ax.grid(alpha=.18);fig.tight_layout()
            fig.savefig(ROOT/f'{split}_{kind}.png');plt.close(fig)


if __name__=='__main__':
    studies()
    if (ROOT/'transfer_point.csv.gz').is_file(): transfer()
