"""Paired whole-trajectory, equal-seed, equal-origin summaries. Seeds never increase the sample count."""
from collections import defaultdict
import json
import numpy as np
import pandas as pd
from .register import HERE,RESULT,ROOT,SEEDS,read,save
from .head import ARMS

ROLES=('selection','locked12','historical22','cylinder7')
METRICS=['mse','tail','dynamic','mean','first20','warm','warm_dynamic','increment','boundary_increment']

def metrics(d):
    a=d.groupby(['file','group','re'],sort=False)
    f=a[['mse','dynamic','mean','increment','boundary_increment','A','Q','A_mean','Q_mean','A_dyn','Q_dyn','ref_mse']].mean()
    ix=['file','group','re']
    f['tail']=d[d.block>=7].groupby(ix).mse.mean()
    f['first20']=d[d.block==1].groupby(ix).mse.mean()
    warm=d[d.block>1].groupby(ix)
    f['warm']=warm.mse.mean()
    f['warm_dynamic']=warm.dynamic.mean()
    f['unstable']=a.failed.max()
    assert np.isfinite(f.to_numpy(dtype=float)).all()
    np.testing.assert_allclose(f.mse,f['mean']+f.dynamic,atol=3e-10)
    np.testing.assert_allclose(f.ref_mse-f.mse,f.A-f.Q,atol=3e-10)
    return f.reset_index()

def paired(a,b,rng):
    left=a.groupby('file')[METRICS].mean().sort_index()
    right=b.groupby('file')[METRICS].mean().sort_index()
    assert left.index.equals(right.index)
    x,y=left.to_numpy(),right.to_numpy()
    n=len(x);idx=rng.integers(0,n,(5000,n))
    gain=100*(1-x.mean(0)/y.mean(0))
    lo,hi=np.quantile(100*(1-x[idx].mean(1)/y[idx].mean(1)),[.025,.975],axis=0)
    win=(x<y).sum(0)
    return [dict(metric=k,files=n,mse_candidate=x[:,i].mean(),mse_reference=y[:,i].mean(),gain_pct=gain[i],
                 ci_low=lo[i],ci_high=hi[i],wins=win[i]) for i,k in enumerate(METRICS)]

def main():
    refs=read(HERE/'candidate-lock.json')['references']
    all_files=[];costs=[]
    for role in ROLES:
        folder=RESULT/role
        for path in sorted(folder.glob('*-blocks.csv.gz')):
            name=path.name[:-len('-blocks.csv.gz')]
            parts=name.split('-');proto,arm=parts[:2];seed=int(parts[2]) if len(parts)==3 else int(read(folder/(name+'-cost.json'))['seed'])
            d=pd.read_csv(path)
            frame=folder/(name+'-frames.csv.gz')
            fx=pd.read_csv(frame,usecols=['file','start','channel','frame','mse'])
            assert d.groupby(['file','start','channel']).block.nunique().eq(9).all()
            assert fx.groupby(['file','start','channel']).frame.nunique().eq(180).all()
            assert len(fx)==len(d)*20 and not fx.duplicated(['file','start','channel','frame']).any()
            np.testing.assert_allclose(fx.mse.mean(),d.mse.mean(),rtol=1e-8,atol=2e-12)
            f=metrics(d).assign(role=role,protocol=proto,arm=arm,seed=seed,
                                 origin_count=d.start.nunique(),kind='candidate' if len(parts)==3 else 'historical')
            all_files.append(f)
            costs.append(dict(role=role,protocol=proto,arm=arm,seed=seed,**{k:v for k,v in read(folder/(name+'-cost.json')).items() if k in ('seconds','forecasts')}))
    files=pd.concat(all_files,ignore_index=True)
    costs=pd.DataFrame(costs)
    files.to_csv(RESULT/'file-seed.csv.gz',index=False,float_format='%.12g')
    costs.to_csv(RESULT/'replay-costs.csv',index=False)
    by=['role','protocol','arm']
    m=files.groupby(by+['file','group','re'],as_index=False).mean(numeric_only=True)
    m.groupby(by+['group','re'])[METRICS].mean().to_csv(RESULT/'conditions.csv',float_format='%.12g')
    m.groupby(by)[METRICS].mean().to_csv(RESULT/'scores.csv',float_format='%.12g')
    files.groupby(by+['seed'])[METRICS].mean().to_csv(RESULT/'seeds.csv',float_format='%.12g')
    rng=np.random.default_rng(231214)
    contrasts=[];fails=[]
    for role in ROLES:
        panel=files[files.role==role]
        for proto,method in refs.items():
            frozen=panel[(panel.protocol==proto[0]) & (panel.arm==method)]
            for arm in ARMS[proto[0]]:
                a=panel[(panel.protocol==proto) & (panel.arm==arm)]
                assert a.seed.nunique()==len(SEEDS)
                other=[('reference',frozen)]
                if proto=='Bstatic':other.append(('B_champion',panel[(panel.protocol=='B') & (panel.arm==refs['B'])]))
                if arm=='ordered':
                    other += [(k,panel[(panel.protocol==proto)&(panel.arm==k)]) for k in ARMS[proto[0]] if k!='ordered']
                for k,b in other:
                    for row in paired(a,b,rng):
                        contrasts.append(dict(role=role,protocol=proto,arm=arm,versus=k,**row))
                byfile=a.groupby('file').mse.mean()
                base=frozen.groupby('file').mse.mean()
                gains=100*(1-byfile/base)
                for name in gains.nsmallest(3).index:
                    fails.append(dict(role=role,protocol=proto,arm=arm,file=name,reference=base[name],
                                      candidate=byfile[name],gain_pct=gains[name]))
        for arm in ('native','simple','affine_mask'):
            a=panel[(panel.protocol=='B')&(panel.arm==arm)]
            b=panel[(panel.protocol=='A')&(panel.arm==arm)]
            for row in paired(a,b,rng):contrasts.append(dict(role=role,protocol='B_vs_A',arm=arm,versus='same weights, only refresh changes',**row))
    pd.DataFrame(contrasts).to_csv(RESULT/'paired.csv',index=False,float_format='%.12g')
    check=pd.DataFrame(contrasts).set_index(['role','protocol','arm','versus','metric'])
    decisions={}
    for proto in refs:
        verdicts={}
        for role in ROLES:
            v=check.loc[role,proto,'ordered','reference','mse']
            controls=ARMS[proto[0]][1:]
            verdicts[role]=dict(total_gain=float(v.gain_pct),lower=float(v.ci_low),
                primary_gate=bool(v.gain_pct>=3 and v.ci_low>0 and
                    check.loc[(role,proto,'ordered','reference','tail'),'gain_pct']>0 and
                    check.loc[(role,proto,'ordered','reference','dynamic'),'gain_pct']>0),
                versus_controls={k:dict(point=float(check.loc[(role,proto,'ordered',k,'mse'),'gain_pct']),
                                        lower=float(check.loc[(role,proto,'ordered',k,'mse'),'ci_low'])) for k in controls})
        decisions[proto]=verdicts
    save(RESULT/'decisions.json',decisions)
    pd.DataFrame(fails).to_csv(RESULT/'worst-files.csv',index=False,float_format='%.12g')
    fork=[]
    for role in ROLES:
        d=pd.read_csv(RESULT/(role+'-fork.csv.gz'))
        d['component']=np.where(d.offset==0,'pulse','propagation')
        # Sum post-intervention effects across the remaining windows, then average root and file.
        df=d.groupby(['protocol','alpha','file','start','root','component']).gain.sum()
        f=df.groupby(['protocol','alpha','file','component']).mean().groupby(['protocol','alpha','component']).mean()
        fork.append(f.reset_index().assign(role=role))
    pd.concat(fork).to_csv(RESULT/'fork-summary.csv',index=False,float_format='%.12g')
    fit=[]
    for p in (RESULT/'checkpoints').glob('*.csv'):
        proto,arm,seed=p.stem.split('-')
        for policy,g in pd.read_csv(p).groupby('policy'):
            fit.append(dict(protocol=proto,arm=arm,seed=seed,policy=policy,seconds=g.seconds.sum(),epochs=len(g)))
    pd.DataFrame(fit).to_csv(RESULT/'fit-costs.csv',index=False)
    lineage=[]
    old=read(ROOT/'research/long_residual_innovation/results/sources.json')
    aff=read(ROOT/'research/autoresearch_error_context/frozen_eval/splits.json')
    manif=read(ROOT/'metadata/manifest.json')['files']
    src=read(HERE/'source-lock.json')['cases']
    for role,rs in src.items():
        for r in {r['file']:r for r in rs}.values():
            name=r['file']
            lineage.append(dict(role=role,file=name,group=r['group'],physical_sha=r['full_velocity_sha'],
                backbone_manifest='|'.join(k for k,v in manif.items() if name in {n['file'] for n in v}),
                archived_corr_fit=name in old['archival_corr_files'],
                old_affine_campaign='|'.join(k for k,v in aff.items() if any(x['file']==name for x in v)),
                exposure='historical foil campaign; new head '+role))
    for r in read(RESULT/'cylinder-identities.json'):
        lineage.append(dict(role='cylinder7',file=r['file'],group=r['group'],window_sha=r['window_sha'],
            backbone_manifest='outside foil manifest',old_affine_campaign='fresh (previous short-window assessment)',
            exposure='previously evaluated, system training exposure unknown: '+r['prior_status']))
    pd.DataFrame(lineage).to_csv(RESULT/'lineage.csv',index=False)
    save(RESULT/'audit.json',dict(frame_files=len(costs),predicted_blocks=int(costs.forecasts.sum()),
          any_unstable=bool(files.unstable.any()),roles=ROLES,trajectory_counts={r:int(files[files.role==r].file.nunique()) for r in ROLES},
          matched_weights=int(sum(1 for _ in (RESULT/'checkpoints').glob('*.pt'))),
          checks=['180 distinct physical leads / channel / origin and nine blocks','per-frame MSE reconciles with blocks','A-Q identity','mean+centered identity','paired files','three fitted seeds per control']))
if __name__=='__main__':main()
