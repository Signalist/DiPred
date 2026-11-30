"""Trajectory-paired summaries. Both starts and all training repetitions stay inside a trajectory."""
from pathlib import Path
import numpy as np
import pandas as pd
from .core import OUT

PERIODS={'first20':(1,20),'mean200':(1,200),'tail200':(161,200),'mean400':(1,400),
         'tail400':(361,400),'mean800':(1,800),'tail800':(761,800)}
COMPARISONS={
    'C':['A','D','E','analogsplit'], 'rank2':['A','C','D','analogsplit'],
    'matched':['A','C','D','analogsplit'],'half':['A','C','D','analogsplit'],
    'frame':['prior','shared','frame_norm','scalar','analogsplit','A'],
    'frame_norm':['A','analogsplit','prior_norm','shared_norm','scalar','flat','stage','distill'],
    'frame_norm_lock':['distill_lock','scalar_lock','analogsplit'],
    'distill':['A','analogsplit','scalar','flat','stage'],'distill_lock':['analogsplit','scalar_lock'],
    'prop_ordered':['analogsplit','analogdiagonal','prop_reversed','prop_diagonal','prop_shared','prop_shuffle','prop_reencode','prop_blockreset','prop_bridge'],
    'prop_parity':['analogsplit','prop_ordered','prop_null','prop_even'],
    'prop_paritylock':['analogsplit','prop_evenlock','prop_meanlock'],
    'prop_reencode':['analogsplit','prop_ordered','prop_diagonal'],
    'ar_rebased':['analogsplit','ar_direct','ar_within','ar_smooth','ar_scrambled'],
    'ar_locked':['analogsplit','ar_rebased'],
    'direction_plus':['distill','flat','analogsplit','analogdiagonal','direction_minus','direction_energy','direction_shuffle','direction_fixed','direction_shared','direction_early','direction_late'],
    'direction_early':['distill','direction_late','analogsplit'],
}
METS=('mse','mean_error','fluct_error','phase','jump_mse','loc_tv','pred_energy','lag1_pred')


def paired(x,y,absolute=False):
    x,y=np.asarray(x,dtype=float),np.asarray(y,dtype=float)
    groups=len(x)
    ids=np.random.default_rng(704).integers(groups,size=(4000,groups))
    def effect(a,b):
        return a-b if absolute else 100*(1-a/np.maximum(b,1e-30))
    delta=effect(x.mean(),y.mean())
    low,high=np.quantile(effect(x[ids].mean(1),y[ids].mean(1)),[.025,.975])
    return dict(effect=delta,low=low,high=high,n=groups,positive=int(np.sum(x>y if absolute else x<y)))


def summarize_rollouts():
    paths=list(OUT.glob('windows_*.csv.gz'))
    if not paths:return
    raw=pd.concat([pd.read_csv(p) for p in paths])
    pieces=[]
    for span,(lo,hi) in PERIODS.items():
        s=raw[raw['first'].between(lo,hi)]
        if hi>440:s=s[s.start==40]
        v=s.groupby(['method','seed','file','group']).mean(numeric_only=True).reset_index()
        pieces.append(v.assign(span=span))
    tracks=pd.concat(pieces,ignore_index=True)
    tracks.to_csv(OUT/'trajectory.csv.gz',index=False)
    z=tracks.groupby(['span','method','seed']).mean(numeric_only=True).reset_index()
    z['energy_ratio']=z.pred_energy/z.true_energy
    z.to_csv(OUT/'scores.csv',index=False)
    comparisons=[]
    for span,vals in tracks.groupby('span'):
        methods={k:v.set_index(['seed','file']) for k,v in vals.groupby('method')}
        for arm,refs in COMPARISONS.items():
            if arm not in methods:continue
            for ref in refs:
                if ref not in methods:continue
                a,b=methods[arm],methods[ref]
                aa=list(a.index.unique('seed'));bb=list(b.index.unique('seed'))
                if ref in ('analogsplit','analogdiagonal','native'):
                    b=pd.concat([b.xs(42,level='seed') for seed in aa],keys=aa,names=['seed','file'])
                seeds=sorted(set(aa)&set(b.index.unique('seed')))
                if not seeds:continue
                av=a.loc[seeds];bv=b.reindex(av.index)
                assert not bv[METS[0]].isna().any()
                slices=[('average',av.groupby('file').mean(numeric_only=True),bv.groupby('file').mean(numeric_only=True))]
                slices += [(str(k),av.xs(k),bv.xs(k)) for k in seeds]
                for scope,ap,bp in slices:
                    for metric in METS:
                        comparisons.append(dict(span=span,method=arm,reference=ref,scope=scope,paired_seeds=','.join(map(str,seeds)),
                                        metric=metric,**paired(ap[metric],bp[metric],metric in ('phase','lag1_pred'))))
    pd.DataFrame(comparisons).to_csv(OUT/'paired.csv.gz',index=False)
    agg=tracks.groupby(['span','method','group']).mean(numeric_only=True)
    agg.to_csv(OUT/'regimes.csv')


def summarize_controlled():
    outputs=[]
    pairs=[]
    for experiment,sets in [('controlled',['dev','confirm','confirm_shift']),('shear',['confirm']),('deformation',['dev','confirm'])]:
        for cohort in sets:
            paths=list(OUT.glob(f'{experiment}_{cohort}.csv.gz'))
            if experiment=='controlled':paths+=list(OUT.glob(f'controlled_{cohort}_[0-9]*.csv.gz'))
            if not paths:continue
            data=pd.concat([pd.read_csv(p) for p in paths])
            if 'backbone' not in data:data['backbone']='bulk'
            if 'fitseed' not in data:data['fitseed']=71301 if experiment!='deformation' else 169055
            for (backbone,prob,span),sub in data.groupby(['backbone','prob','span']):
                key=dict(experiment=experiment,cohort=cohort,backbone=backbone,prob=prob,span=span)
                for group,table in [('average',sub)]+[(str(k),v) for k,v in sub.groupby('fitseed')]:
                    tr=table.groupby(['arm','track']).mean(numeric_only=True).reset_index()
                    for nm,v in tr.groupby('arm'):
                        outputs.append(dict(key,scope=group,arm=nm,**v.drop(columns=['track','fitseed','prob']).mean(numeric_only=True).to_dict()))
                    pv=tr.pivot(index='track',columns='arm',values='mse')
                    comparisons={'parity':['native','background','ordered','reversed','shared','even','null','diagonal'],
                                 'ordered':['reversed','shared','background'],'mixture':['ordered','even','reverse','uniform','scale','background']}
                    for a,refs in comparisons.items():
                        for b in refs:
                            if a in pv and b in pv:pairs.append(dict(key,scope=group,method=a,reference=b,**paired(pv[a],pv[b])))
    pd.DataFrame(outputs).to_csv(OUT/'controlled_summary.csv.gz',index=False)
    pd.DataFrame(pairs).to_csv(OUT/'controlled_paired.csv.gz',index=False)


if __name__=='__main__':
    summarize_rollouts()
    summarize_controlled()
