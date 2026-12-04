"""Equal-file inference with fixed fitted seeds, paired bands and both error clocks."""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *
from .score import METRICS

BANDS={'all':(0,200),'1-20':(0,20),'21-40':(20,40),'41-100':(40,100),'101-200':(100,200),'last':(199,200)}


def geom(t):
    t=t.copy()
    t['net']=t.base-t.mse
    t['gain_native']=100*(1-t.mse/t.native)
    t['gain_base']=100*t.net/t.base
    t['rho']=t.direction/(2*np.sqrt(t.base*t.energy)).where(t.energy>0)
    t['amp']=np.sqrt(t.energy/t.base)
    np.testing.assert_allclose(t.net,t.direction-t.energy,atol=2e-10,rtol=1e-7)
    return t


def reduce(t,keys):
    return t.groupby(keys,as_index=False)[METRICS].mean()


def pairs(a,refs):
    w=a.pivot(index='file',columns='arm',values='mse')
    assert np.isfinite(w.values).all()
    ids=np.random.default_rng(79).integers(len(w),size=(5000,len(w)))
    vals=w.values
    draws=vals[ids].mean(1)
    out=[]
    for ref in dict.fromkeys(refs):
        if ref not in w:continue
        gains=100*(1-draws/draws[:,w.columns.get_loc(ref),None])
        for j,arm in enumerate(w.columns):
            z=np.quantile(gains[:,j],[.025,.975])
            out.append(dict(arm=arm,ref=ref,gain=100*(1-w[arm].mean()/w[ref].mean()),lo=z[0],hi=z[1],
                            wins=int((w[arm]<w[ref]).sum()),files=len(w)))
    return out


def access_interactions(w):
    files=w.pivot(index='file',columns='arm',values='mse')
    ids=np.random.default_rng(79).integers(len(files),size=(5000,len(files)))
    rows=[]
    for a,b in [('PF','PD'),('GF','GD'),('GF','PF'),('GD','PD')]:
        av=files[[a,a+'-zero',b,b+'-zero']].values
        def calc(x):
            return 100*((1-x[...,0]/x[...,1])-(1-x[...,2]/x[...,3]))
        x=calc(av.mean(0));d=calc(av[ids].mean(1));lo,hi=np.quantile(d,[.025,.975])
        rows.append(dict(arm=a,ref=b,memory_benefit_difference_pp=x,lo=lo,hi=hi))
    return rows


def run(role):
    lock=read_json(OUT/'freeze.json');root=OUT/'scores'/role
    dest=OUT/'analysis'/role;dest.mkdir(parents=True,exist_ok=True)
    receipts={str(p.relative_to(root)):digest(p) for p in sorted(root.glob('*/*')) if p.is_file()}
    signature=dict(inputs=receipts,code=digest(Path(__file__)))
    done=dest/'complete.json'
    expected=4+len(lock['arms'])+11+(6+int('four' in lock['arms']) if lock['allow_A1'] else 0)
    assert len(receipts)==expected*len(SEEDS)*2
    if done.exists() and read_json(done)==signature:return
    frames=[];leads=[]
    for p in sorted(root.glob('*/*.npz')):
        arm=p.parent.name;seed=int(p.stem)
        v=np.load(p)['v'];log=pd.read_csv(p.with_suffix('.csv.gz'))
        assert v.shape==(len(log),2,L,len(METRICS)) and np.isfinite(v).all()
        for band,(i,j) in BANDS.items():
            m=pd.DataFrame(v[:,:,i:j].mean((1,2)),columns=METRICS)
            frames.append(m.assign(arm=arm,seed=seed,band=band,file=log.file,group=log.group,round=log['round']))
        for name,g in log.groupby('file'):
            m=pd.DataFrame(v[g.index].mean(0).reshape(2*L,-1),columns=METRICS)
            leads.append(m.assign(arm=arm,seed=seed,file=name,group=g.iloc[0].group,lead=np.tile(np.arange(1,L+1),2),
                                  channel=np.repeat(['u','v'],L)))
    a=pd.concat(frames,ignore_index=True);lead=pd.concat(leads,ignore_index=True)
    dest=OUT/'analysis'/role;dest.mkdir(parents=True,exist_ok=True)
    geom(reduce(lead,['arm','seed','group','channel','lead'])).to_csv(dest/'channel-lead.csv.gz',index=False)
    geom(reduce(lead,['arm','seed','file','channel'])).to_csv(dest/'file-channel.csv.gz',index=False)
    rounds=geom(reduce(a[a.band=='all'],['arm','seed','file','round']))
    rounds.to_csv(dest/'round.csv.gz',index=False)
    geos=[];paired=[];interaction=[];physical=[]
    sets=[(role,a)]+([(str(k),g) for k,g in a.groupby('group')] if role=='long' else [])
    refs=['Native','C0',lock['fair_ref'],'none','always','GF','single','latent','linear','PD','PF','GD','oldB','bias','observed','two']
    refs+=['GF-'+s for s in ['zero','reverse','early','late','bias']]
    refs+=['latent-noendpoint','linear-noendpoint','single-noendpoint']
    refs+=['PD-zero','PF-zero','GD-zero','GF-A1','single-A1','latent-A1','none-A1','always-A1']
    for cohort,t in sets:
        for stage,rows in [('full',t),('cold',t[t['round']==1]),('second',t[t['round']==2]),
                           ('post',t[t['round']>1]),('later',t[t['round']>2])]:
            units=reduce(rows,['arm','seed','file','band'])
            physical.append(geom(units).assign(cohort=cohort,stage=stage))
            file=reduce(units,['arm','file','band'])
            geos.append(geom(reduce(file,['arm','band'])).assign(cohort=cohort,stage=stage))
            for band,g in file.groupby('band'):
                paired.extend(dict(cohort=cohort,stage=stage,band=band,**r) for r in pairs(g,refs))
                interaction.extend(dict(cohort=cohort,stage=stage,band=band,**r) for r in access_interactions(g))
    pd.concat(geos).to_csv(dest/'summary.csv.gz',index=False)
    pd.concat(physical).to_csv(dest/'trajectory-seed.csv.gz',index=False)
    pd.DataFrame(paired).to_csv(dest/'paired.csv.gz',index=False)
    pd.DataFrame(interaction).to_csv(dest/'access-interactions.csv.gz',index=False)
    panels=[('matched',['Native','C0',lock['fair_ref'],'GF','latent','linear','single','two']),
            ('memory',['C0','PD','PF','GD','GF','none','bias','observed','oldB'])]
    if lock['allow_A1']:panels.append(('updates',['C0','GF','GF-A1','none-A1','always-A1','single-A1','two-A1']))
    for cohort,t in [(role,lead)]+([(str(k),g) for k,g in lead.groupby('group')] if role=='long' else []):
        agg=geom(reduce(t,['arm','lead']))
        for group,arms in panels:
            for key,units in [('mse','Physical MSE'),('gain_native','MSE reduction vs Native (%)')]:
                fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
                for arm in dict.fromkeys(arms):
                    s=agg[agg.arm==arm];ax.plot(s.lead,s[key],label=arm,lw=1.3)
                ax.set(xlabel='Forecast lead (frames)',ylabel=units,title=cohort+' | '+group,xlim=(1,L))
                ax.grid(alpha=.2);ax.legend(ncol=4,fontsize=8)
                fig.savefig(dest/f'{cohort}-{group}-{key}.png',dpi=160);plt.close(fig)
    save_json(done,signature)
    print('analyzed',role,flush=True)


if __name__=='__main__':
    for role in sys.argv[1:]:run(role)
