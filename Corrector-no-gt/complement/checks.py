"""Cross-check every frozen case key, arm, horizon, accounting identity and archive."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .data import OUT,SEEDS,save
from .seal import verify
from .followup import verify as followup
from .trial import ARMS,TRANSFER
from .stopping import PLANS

def main():
    c=verify();ext=followup();items=[];counts={};errors=[]
    generated={}
    for tag,cohort in c['cohorts'].items():
        d=cohort['reference']
        identities={(r['file'],s) for r in cohort['records'] for s in cohort['starts']}
        runs=[(d,SEEDS,ARMS)]
        if tag in ('station_middle','paired_sim'):runs+=[('airfoil',SEEDS,TRANSFER),('dipred',[42],TRANSFER)]
        for k,seeds,arms in runs:
            for s in seeds:
                p=OUT/f'trial_{tag}_{k}_{s}.npz'
                with np.load(p) as a:
                    if set(zip(a['files'],a['start']))!=identities or list(a['arm'])!=list(arms):raise AssertionError(p)
                    z=a['values'].astype('f8')
                    assert z.shape==(len(identities),len(arms),60,6) and np.isfinite(z[:,:,:,:4]).all()
                    assert (z[:,:,:,5]==np.isfinite(z[:,:,:,4])).all()
                    mse=z[:,:,:,0]
                    terr=np.max(np.abs(mse-z[:,:,:,1]-z[:,:,:,2])/np.maximum(mse,1.e-12))
                    assert terr<1e-5
                    g=a['geometry'].astype('f8');deep=list(a['deep']);idx=[list(a['arm']).index(n) for n in deep]
                    perr=np.max(np.abs(g[:,:,:,:,:3].sum(-1)-mse[:,idx,:,None])/np.maximum(mse[:,idx,:,None],1e-12))
                    assert perr<1e-4
                    assert (z[:,arms.index('native'),:,5]==1).all() and (z[:,arms.index('reference'),:,5]==0).all()
                    hand=json.loads((OUT.parent/'weights'/f'{d}_handoff.json').read_text())
                    assert (z[:,arms.index('smooth'),:,5].sum(1)==sum(hand['smooth'])).all()
                    if 'pod_compact_ordered' in arms:assert (z[:,arms.index('pod_compact_ordered'),:,5].sum(1)==sum(hand['smooth'])).all()
                    items.append(dict(tag=tag,kind=k,seed=s,records=len(cohort['records']),prefixes=len(identities),arms=len(arms),steps=60,
                                      time_accounting=terr,spatial_accounting=perr,finite=True))
        for s in SEEDS:
            f=pd.read_csv(OUT/f'fork_{d}_{tag}_{s}.csv.gz')
            assert len(f)==len(identities)*11 and not f.duplicated(['file','re','start','t']).any()
            assert set(zip(f.file.astype(str),f.start))==identities
        if not (OUT/f'reliability_{tag}_{d}.csv.gz').exists():raise AssertionError(tag)
    cfg=json.loads((OUT/'ledger.json').read_text())['roles']
    for k in ('station','forced'):
        fit={r['re'] for r in cfg[k+'_fit']};dev={r['re'] for r in cfg[k+'_dev']}
        target={r['re'] for r in cfg['forced_test' if k=='forced' else 'station_known']}
        assert not(fit&dev or fit&target or dev&target)
    for tag,records in ext['roles'].items():
        keys={(r['file'],s) for r in records for s in r['starts']}
        for s in SEEDS:
            path=OUT/f'stopping_eval_{tag}_{s}.csv.gz'
            tab=pd.read_csv(path);assert not tab.duplicated(['file','start','j','arm']).any()
            assert set(zip(tab.file,tab.start))==keys and len(tab)==len(keys)*60*(2+2*len(PLANS['forced'])+1)
            assert np.isfinite(tab.mse).all()
            h=pd.read_csv(OUT/f'hindcast_eval_{tag}_{s}.csv.gz')
            assert len(h)==len(keys)*5 and np.isfinite(h.loss).all()
            for row in json.loads((OUT/f'stopping_check_{tag}_{s}.json').read_text()):errors.append(row['max_error_over_prefix_rms'])
        counts[tag]=dict(trajectories=len(records),res=len({r['re'] for r in records}),origins=len(keys))
    budgets={k:json.loads((OUT/f'cost_{k}.json').read_text()) for k in ('station','forced')}
    for k,b in budgets.items():assert all(r['finite'] and len(r['seconds'])==5 for r in b['rows'])
    save(OUT/'final_checks.json',dict(primary_panels=items,supplementary_cohorts=counts,supplementary_independent_deployment_max=max(errors),
                                      static_parent_assets=114,registered_assets=len(c['assets']),supplemental_registered_assets=len(ext['assets'])))
    print('verified',len(items),'primary archives and',len(counts),'supplemental cohorts',max(errors),flush=True)
if __name__=='__main__':main()
