"""Integrity checks for all predeclared models, source folds, and held-file measurements."""
import argparse
import json
import numpy as np
import pandas as pd
from PIL import Image
from risk_data import HERE,CACHE,FAMILIES,HOLDS,sha


def main(check_cache):
    manifests=json.loads((HERE/'source_cache.json').read_text())
    if check_cache:
        for k,v in manifests.items():
            assert sha(CACHE/k)==v['sha256']
    runs=[json.loads(p.read_text()) for p in sorted(HERE.glob('*_receipt.json'))]
    assert len(runs)==46
    for r in runs:
        tag=r['tag']
        assert r['weight_sha']==sha(HERE/(tag+'.pt')) and r['params']==19854 and r['budget']==900
        q=pd.read_csv(HERE/(tag+'_curve.csv.gz'))
        assert q.step.tolist()==list(range(901))
        assert q.loc[q.validation.idxmin(),'step']==r['selected']
        g=r['active'];assert r['fold'] not in g
        weights=q[q.step<900][['weight_'+s for s in g]]
        assert np.max(np.abs(weights.sum(1).to_numpy()-1))<2.e-6
        if r['arm'].endswith('erm'):
            assert (weights.std().abs()<1e-7).all()
    table=pd.DataFrame(runs)
    assert (table.groupby(['route','fold','seed']).order_sha.nunique()==1).all()
    totals=[]
    for filename in (HERE.glob('*_leads.csv.gz')):
        t=pd.read_csv(filename)
        ks=['route','seed','fold','arm','domain','file','origin','rate']
        assert t.groupby(ks).lead.nunique().eq(20).all() and t.groupby(ks).size().eq(20).all()
        totals.append(len(t))
    f=pd.read_csv(HERE/'file_scores.csv.gz')
    held=f[(f.status=='held')&(f.arm=='full_robust')]
    assert set(held.domain)==set(HOLDS) and len(held)==72
    assert held.groupby('seed').size().to_list()==[24,24,24]
    for seed in (42,7,109):
        lock=json.loads((HERE/f'clean_rotations_{seed}_900_freeze.json').read_text())
        for fold,grp in lock.items():
            ref=json.loads((HERE/f'clean_{fold}_reference.json').read_text())
            assert ref['active']==[g for g in FAMILIES if g!=fold]
            assert set(ref['source'])=={f'{part}_{g}.pt' for g in ref['active'] for part in ('fit','val')}
            for arm,r in grp.items():assert r['weight_sha']==sha(HERE/(r['tag']+'.pt'))
    for p in [*HERE.glob('*_gain.png'),*HERE.glob('*_mse.png')]:
        with Image.open(p) as im:assert im.width*2==im.height*5
    audit=json.loads((HERE/'issue_audit.json').read_text())
    assert all(r['backbone_labels']==([] if '_hist_' in r['tag'] else [99,66,33,0]) for r in audit)
    assert len(list(HERE.glob('*_gain.png')))==3
    report=dict(fitted_heads=len(runs),updates=sum(r['budget'] for r in runs),presentations=sum(r['sample_presentations'] for r in runs),
        parameter_count=19854,seeds=[42,7,109],held_files_per_seed=24,held_family_count=3,held_plots_5_to_2=6,
        physical_lead_records_including_references=sum(totals),six_source_roles=list(sorted(set(v['role'] for v in manifests.values()))),
        max_cached_live_field_difference=max(r['max_cache_vs_live'] for r in audit))
    (HERE/'verified.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--cache',action='store_true')
    main(ap.parse_args().cache)
