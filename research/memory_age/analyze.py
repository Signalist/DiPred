"""Equal-trajectory contrasts at matched issues. Resample complete trajectories with fixed seeds."""
import numpy as np
import pandas as pd
from .common import OUT,parent
from .score import BASE

BANDS={'all':(0,200),'1-5':(0,5),'6-10':(5,10),'11-20':(10,20),'1-20':(0,20),
       '21-40':(20,40),'41-100':(40,100),'101-200':(100,200),'last':(199,200)}
ROLES=('assessment','external','long','expanded')
PAIR=[('map','always'),('map','oldB'),('map','map_zero'),('map','C0'),('map','Native'),('map','hold'),
      ('GF','map'),('tail','map'),('GF','tail'),('GF','GF_mean'),('GF','GF_reverse'),('GF','GF_reverse_pair'),
      ('GF','always'),('GF','oldB'),('oldB','always'),('GF','hold'),('GF','motion'),
      ('prior_map','map'),('prior_GF','GF')]


def band_rows():
    for role in ROLES:
        for p in sorted((OUT/'scores'/role).glob('*/*.npz')):
            m=pd.read_csv(p.with_suffix('.csv.gz'))
            m['cohort']=m.group.map(lambda g:role+'_'+g) if role in ('long','expanded') else role
            with np.load(p) as a:
                ref=a['shared'][m.start.to_numpy()//200];v=a['values']
                for band,(lo,hi) in BANDS.items():
                    x=m[['cohort','file','start','lag','arm','seed','spread']].copy()
                    x['band']=band
                    x[a['value_names'].tolist()]=v[:,:,lo:hi].mean((1,2))
                    x[a['shared_names'].tolist()]=ref[:,:,lo:hi].mean((1,2))
                    yield x


def paired(table,comparisons,meta):
    wide=table.groupby(['file','arm','band']).mse.mean().unstack(['arm','band'])
    names=wide.columns.get_level_values(0)
    n=len(wide)
    draw=np.random.default_rng(79).integers(n,size=(5000,n))
    rows=[]
    for a,b in comparisons:
        if a not in names or b not in names:continue
        x=wide[a];y=wide[b]
        assert np.isfinite(x).all().all() and np.isfinite(y).all().all()
        xv=x.to_numpy();yv=y.to_numpy()
        boot=100*(1-xv[draw].mean(1)/yv[draw].mean(1))
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
        if n<2:lo[:]=np.nan;hi[:]=np.nan
        gains=100*(1-xv.mean(0)/yv.mean(0))
        for j,band in enumerate(x.columns):
            rows.append(dict(**meta,band=band,arm=a,ref=b,files=n,gain=gains[j],lo=lo[j],hi=hi[j],
                             wins=int((xv[:,j]<yv[:,j]).sum()),method=xv[:,j].mean(),reference=yv[:,j].mean()))
    return rows


def study():
    rows=pd.concat(band_rows(),ignore_index=True)
    assert set(rows.cohort)=={'assessment','external','long_cylinder','long_controlled_cylinder',
                                'expanded_cylinder','expanded_controlled_cylinder'}
    threshold=parent.read_json(OUT/'freeze.json')['threshold'];results=[]
    mean_cols=['mse','native','base','direction','energy','step_mse','step_native','step_base']
    units=[];strata=[]
    for cohort,g in rows.groupby('cohort'):
        for stage,age in [('cold',0),('second',1),('full_latest',1),
                          *[(s,d) for s in ['post','fourth'] for d in [1,2,3]]]:
            valid=g.start.eq(0) if stage=='cold' else g.start.eq(200) if stage=='second' else (
                g.start.ge(0) if stage=='full_latest' else g.start.ge(200*age) if stage=='post' else g.start.eq(600))
            p=g[valid]
            is_age=p.lag.eq(age) | ((stage=='full_latest') & p.start.eq(0))
            p=p[p.arm.isin(BASE) | is_age].copy()
            # Copy the donor statistic to controls on the exact target, before binning whole comparisons.
            keys=['file','seed','start','band']
            cov=p[p.arm=='map'].set_index(keys).spread
            p['state']=pd.MultiIndex.from_frame(p[keys]).map(cov).to_numpy()
            by=['file','seed','arm','band']
            means=p.groupby(by,as_index=False)[mean_cols].mean()
            units.append(means.assign(stage=stage,age=age,cohort=cohort))
            groups={'all':p}
            if stage in ('post','fourth'):
                groups.update(low=p[p.state<=threshold],high=p[p.state>threshold])
            for label,data in groups.items():
                meta=dict(cohort=cohort,stage=stage,age=age,stratum=label)
                strata.append(dict(**meta,files=data.file.nunique(),issues=len(data[['file','start']].drop_duplicates())))
                if len(data):
                    pairs=PAIR if label=='all' else [('GF','map'),('tail','map'),('GF','GF_reverse_pair')]
                    results.extend(paired(data,pairs,meta))
        q=g[(g.start==600)&(g.arm.isin(['map','GF','oldB','map_zero']))].copy()
        q['arm']=q.arm+'@'+q.lag.astype(str)
        comp=[(a+'@'+str(d),a+'@1') for a in ('map','GF','oldB','map_zero') for d in (2,3)]
        results.extend(paired(q,comp,dict(cohort=cohort,stage='fourth_cross_age',age=0,stratum='all')))
    dest=OUT/'analysis';dest.mkdir(exist_ok=True)
    pd.DataFrame(results).to_csv(dest/'paired.csv.gz',index=False)
    pd.concat(units).to_csv(dest/'trajectory-seed.csv.gz',index=False)
    pd.DataFrame(strata).to_csv(dest/'coverage.csv',index=False)
    print('analyzed',len(results),'paired contrasts',flush=True)


if __name__=='__main__':study()
