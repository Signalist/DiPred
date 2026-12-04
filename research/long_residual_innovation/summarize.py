import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .core import *
from .score import BLOCKS,FRAMES
from .data import inventory
from .pulse import PULSES

PERIODS={'first20':(1,1),'first100':(1,5),'full200':(1,10),'middle':(4,7),'last40':(9,10),
         'full400':(1,20),'full600':(1,30),'201-400':(11,20),'401-600':(21,30)}

def tags(path):
    role,kind,seed=path.name.split('.')[0].split('-')
    return dict(role=role,model=kind,seed=int(seed))

def paired(a,b):
    x=a.to_numpy('d');y=b.to_numpy('d')
    rng=np.random.default_rng(73104);ix=rng.integers(len(x),size=(5000,len(x)))
    boot=100*(1-y[ix].mean(1)/x[ix].mean(1))
    absolute=x-y
    return dict(gain=100*(1-y.mean()/x.mean()),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),
                abs=absolute.mean(),wins=int((absolute>1e-12).sum()),losses=int((absolute < -1e-12).sum()),
                files=len(x),largest_share=np.max(np.abs(absolute))/max(np.abs(absolute).sum(),1e-20))

def summarize():
    lock=json.loads((OUT/'study-lock.json').read_text())
    blocks=pd.concat([pd.read_csv(p).assign(**tags(p)) for p in sorted(BLOCKS.glob('*.csv.gz'))],ignore_index=True)
    group=['role','model','seed','file','group','aoa','re']
    excluded=set(group+['start','block','channel'])
    vals=[k for k in blocks if k not in excluded and k!='failed']
    parts=[]
    for period,(a,b) in PERIODS.items():
        g=blocks[blocks.block.between(a,b)]
        keep=g.groupby(['role']).block.transform('max')==b
        g=g[keep]
        if not len(g):continue
        v=g.groupby(group+['channel'])[vals].mean()
        v['failed']=g.groupby(group+['channel']).failed.max()
        parts.append(v.reset_index().assign(period=period))
    scores=pd.concat(parts,ignore_index=True)
    scores.to_csv(OUT/'file-seed-channel.csv.gz',index=False,float_format='%.10g')
    metric=['mse','mean','dyn','increment','pred_power','truth_power','failed']
    per=scores.groupby(['role','model','period','seed','file','group','aoa'],as_index=False)[metric].mean()
    avg=per.groupby(['role','model','period','file','group','aoa'],as_index=False)[metric].mean()
    headline=avg.groupby(['role','model','period'])[metric].mean()
    headline['failed_files']=avg.assign(flag=avg.failed>0).groupby(['role','model','period']).flag.sum()
    headline.loc[headline.failed_files>0,['mse','mean','dyn','increment']]=np.inf
    headline.to_csv(OUT/'scores.csv')
    per.groupby(['role','model','period','seed'])[metric].mean().to_csv(OUT/'seed-scores.csv')
    for attr in ('group','aoa','channel'):
        scores.groupby(['role','model','period',attr])[metric].mean().to_csv(OUT/f'by-{attr}.csv')
    cols=[c for c in vals if c.startswith(('direct_','prior_','archived_','simple_','local_','corr_','region'))]
    scores.groupby(['role','model','period'])[cols].mean().to_csv(OUT/'attribution.csv')
    curves=blocks.groupby(['role','model','block','file'],as_index=False)[metric].mean().groupby(['role','model','block'])[metric].mean()
    curves.to_csv(OUT/'block-curves.csv')
    pairs=[]
    for (role,period),part in per.groupby(['role','period']):
        names=sorted(part.model.unique())
        for model in names:
            refs={'simple','native','mean318','archived_direct',lock['strong_direct'],lock['free'],'strong_free','corr','corr_refit'}
            if model=='split_fresh':refs.add('free_fresh')
            if model=='split':refs.add('free')
            for ref in sorted(refs.intersection(names)-{model}):
                l=part[part.model==ref];r=part[part.model==model]
                seeds=sorted(set(l.seed)&set(r.seed))
                l=l[l.seed.isin(seeds)].groupby('file');r=r[r.seed.isin(seeds)].groupby('file')
                a,b=l[metric].mean(),r[metric].mean(); assert a.index.equals(b.index)
                failed=a.failed.gt(0)|b.failed.gt(0)
                stat={} if failed.any() else paired(a.mse,b.mse)
                grp=l.group.first().values
                leave=[100*(1-b.mse[grp!=q].mean()/a.mse[grp!=q].mean()) for q in set(grp) if (grp!=q).any()]
                pairs.append(dict(role=role,period=period,model=model,reference=ref,seeds=','.join(map(str,seeds)),
                    failures=int(failed.sum()),mean_gain=a['mean'].mean()-b['mean'].mean(),dyn_gain=a.dyn.mean()-b.dyn.mean(),
                    increment_gain=a.increment.mean()-b.increment.mean(),leave_min=min(leave) if leave else np.nan,
                    leave_max=max(leave) if leave else np.nan,**stat))
    pd.DataFrame(pairs).to_csv(OUT/'paired.csv',index=False)
    fields=['mse','dyn','increment','pred_power','truth_power','A_vs_direct','Q_vs_direct']
    frames=[];failure=[]
    for p in FRAMES.glob('*.csv.gz'):
        a=pd.read_csv(p);g=tags(p)
        bad=a.failure|~np.isfinite(a.mse)
        if bad.any():failure.append(a[bad][['file','start','lead','channel','mse','peak']].assign(**g))
        frames.append(a.groupby(['file','channel','lead'])[fields].mean().groupby(level=[1,2]).mean().reset_index().assign(**g))
    pd.concat(failure or [pd.DataFrame(columns=['role','model','seed','file','start','lead','channel','mse','peak'])]).to_csv(OUT/'failures.csv',index=False)
    lead=pd.concat(frames,ignore_index=True)
    lead.to_csv(OUT/'lead-curves.csv.gz',index=False,float_format='%.8g')
    lead=lead.groupby(['role','model','lead']).mse.mean()
    for horizon in (200,600):
        fig,ax=plt.subplots(3,2,figsize=(12,9),constrained_layout=True)
        for i,role in enumerate(('historical22','locked12')):
            for model in dict.fromkeys(['native','simple','mean318','archived_direct','corr',lock['free'],lock['split'],'strong_split',lock['strong_direct']]):
                v=lead.loc[role,model].iloc[:horizon]
                ax[0,i].plot(v.index,v*1e6,label=model,lw=1)
                w=curves.loc[role,model].iloc[:horizon//20]
                ax[1,i].plot(20*w.index,w['mean']*1e6,lw=1)
                ax[2,i].plot(20*w.index,w['dyn']*1e6,lw=1)
            ax[0,i].set_title(role);ax[2,i].set_xlabel('Physical forecast lead')
        ax[0,0].set_ylabel('Velocity MSE × 10⁶');ax[1,0].set_ylabel('Block-mean error × 10⁶')
        ax[2,0].set_ylabel('Within-block error × 10⁶')
        ax[0,0].legend(fontsize=7,ncol=2)
        fig.savefig(OUT/f'curves-{horizon}.png',dpi=145);plt.close(fig)
    exclusions=[]
    for role in ['fit','selection','historical22','locked12','short_extra']:
        for r in inventory(role):
            exclusions.append(dict(role=role,file=r['file'],start=r['start'],frames=r['frames'],
                                  eligible200=r['start']+220<=r['frames'],eligible400=r['start']+420<=r['frames'],
                                  eligible600=r['start']+620<=r['frames'],evaluated_to=200 if role in ('fit','short_extra') else 600))
    pd.DataFrame(exclusions).to_csv(OUT/'horizon-eligibility.csv',index=False)

def fork_summary():
    main=pd.read_csv(OUT/'file-seed-channel.csv.gz').query("period=='full200'")
    records=[];byoff=[];attr=[];failures=[];motion=[]
    for p in sorted(PULSES.glob('*.csv.gz')):
        tag=tags(p);g=pd.read_csv(p)
        bad=g.failed.astype(bool)|~np.isfinite(g.mse)
        if bad.any(): failures.append(g[bad].assign(**tag))
        ix=['file','start','channel','root','offset']
        wide=g.pivot(index=ix,columns='arm',values='gain').reset_index()
        wide['interaction']=wide.both-wide['mean']-wide.dynamic
        for (name,start,cum),end in [(('local',0,False),0),(('next20',1,False),1),(('next40',2,False),2),
                                    (('next100',5,False),5),(('following40',1,True),2),(('following100',1,True),5)]:
            group=wide[wide.offset.between(start,end)].groupby(ix[:-1])[['mean','dynamic','both','interaction']].mean()
            local=wide[wide.offset==0].set_index(ix[:-1]).both
            group['local_pos_later_neg']=(local>1e-12)&(group.both < -1e-12)
            group['positive']=(group.both>1e-12)
            group['local_positive']=(local>1e-12)
            records.append(group.reset_index().assign(period=name,**tag))
        for metric in ('mean','dyn'):
            field=g.pivot(index=ix,columns='arm',values=metric)
            net=(field['none']-field['both']).rename('gain').reset_index()
            v=net.groupby(['file','offset','channel']).gain.mean().reset_index()
            motion.append(v.assign(component=metric,**tag))
        use=wide[wide.root+wide.offset<=10].copy()
        use['segment']=np.where(use.offset==0,'immediate','propagated')
        v=use.groupby(['file','start','channel','segment'])[['both','mean','dynamic','interaction']].sum()/10
        v=v.groupby(['file','segment']).mean().reset_index().assign(**tag)
        attr.append(v)
        off=g.groupby(['file','root','offset','arm'])[['mse','mean','dyn','gain']].mean().groupby(['root','offset','arm']).mean()
        byoff.append(off.reset_index().assign(**tag))
    pd.concat(failures or [pd.DataFrame(columns=['file','root','offset','arm','role','model','seed','failed'])]).to_csv(OUT/'fork-failures.csv',index=False)
    detail=pd.concat(records)
    detail.to_csv(OUT/'fork-periods.csv.gz',index=False,float_format='%.9g')
    detail.groupby(['role','model','period','file'])[['mean','dynamic','both','interaction','local_pos_later_neg','positive','local_positive']].mean().groupby(level=[0,1,2]).mean().to_csv(OUT/'fork-effects.csv')
    pd.concat(motion).to_csv(OUT/'fork-components-by-file.csv.gz',index=False)
    pd.concat(byoff).to_csv(OUT/'fork-offsets.csv.gz',index=False)
    attribution=pd.concat(attr)
    attribution.to_csv(OUT/'fork-by-file.csv.gz',index=False)
    rec=[]
    for (role,model,seed),v in attribution.groupby(['role','model','seed']):
        part=main[(main.role==role)&(main.seed==seed)].groupby(['model','file']).mse.mean()
        sums=v.pivot(index='file',columns='segment',values='both')
        d=part['simple']-part[model]
        err=(sums.sum(1)-d).abs().max()
        assert err<2e-8,(role,model,seed,err)
        rec.append(dict(role=role,model=model,seed=seed,instant=sums.immediate.mean(),subsequent=sums.propagated.mean(),
                        total=d.mean(),max_file_closure=err))
    pd.DataFrame(rec).to_csv(OUT/'switch-decomposition.csv',index=False)
    uncertainty=[]
    for (role,model,segment),g in attribution.groupby(['role','model','segment']):
        f=g.groupby('file').both.mean().to_numpy()
        rng=np.random.default_rng(3508)
        boot=f[rng.integers(len(f),size=(5000,len(f)))].mean(1)
        uncertainty.append(dict(role=role,model=model,segment=segment,files=len(f),average=f.mean(),
                                lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),positive_files=int((f>0).sum())))
    pd.DataFrame(uncertainty).to_csv(OUT/'switch-intervals.csv',index=False)

if __name__=='__main__':
    import sys
    fork_summary() if 'fork' in sys.argv else summarize()
