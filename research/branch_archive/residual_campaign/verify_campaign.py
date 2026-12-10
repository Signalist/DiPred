"""Offline release integrity and numerical checks, without opening external fields."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from campaign_tables import paired

ROOT=Path(__file__).resolve().parent


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads((ROOT/p).read_text())


def main():
    checks={}
    for filename,key in [('budget_manifest.json','files'),('COUPLED_IDENTITIES.json','sha256'),('fine_manifest.json','weights'),('fine_manifest.json','code'),('transfer_freeze.json','weights')]:
        expected=read(filename)[key]
        for name,sha in expected.items():
            p=ROOT/name
            if not p.is_file():p=ROOT.parent/name
            assert p.is_file() and digest(p)==sha,(filename,name)
        checks[filename+' '+key]=len(expected)
    panel=read('panel.json');cache=read('transfer_cache.json')
    assert len(panel['selected'])==len(cache['rows'])==24
    assert cache['panel']==digest(ROOT/'panel.json')
    assert [(r['domain'],r['file']) for r in panel['selected']]==[(r['domain'],r['file']) for r in cache['rows']]
    assert all(r['denoise']==8 and r['fno_calls']==2 for r in cache['rows'])
    checks['external_original_trajectories']=24;checks['windows']=48
    qs=pd.read_csv(ROOT/'transfer_queries.csv.gz')
    field=qs[(qs.arm=='corr_w72')&(qs.members==32)]
    assert len(field)==24*2*3*6 and field.crps.notna().all()
    point=pd.read_csv(ROOT/'transfer_point.csv.gz')
    assert (point.groupby(['split','reference','arm','file','origin']).lead.nunique()==20).all()
    raw=point[point.reference=='dipred_direct'].groupby(['split','file','arm']).mse.mean().unstack()
    pairs_table=pd.read_csv(ROOT/'transfer_point_pairs.csv')
    published=pairs_table[(pairs_table.reference=='dipred_direct')&(pairs_table.segment=='all')&(pairs_table.metric=='mse')&(pairs_table.arm=='wide_antithetic')&(pairs_table.reference_arm=='reference')]
    for row in published.itertuples():
        files=raw.loc[row.split]
        result=paired(files.wide_antithetic,files.reference)
        assert abs(result['gain']-row.gain)<1e-8
    for p in list(ROOT.glob('*cylinder_*png'))+list(ROOT.glob('fine_*mse*.png'))+list(ROOT.glob('fine_*gain*.png')):
        w,h=Image.open(p).size;assert w*2==5*h,p
    cv=pd.read_csv(ROOT/'wide_confirmation/queries_pairs.csv')
    cv=cv[(cv.arm=='wide_mean_score')&(cv.subset=='Q1-3')&(cv.reference=='dipred_direct')].set_index('split')
    assert cv.loc['controlled_cylinder','lo']>0 and cv.loc['cylinder','hi']<0
    checks['direct_query_gain_three_seed_percent']=cv['gain'].to_dict()
    replay=pd.read_csv(ROOT/'issue_checks.csv')
    assert (replay[replay.rep==-1].max_abs_replay==0).all()
    checks['identical_real_window_batch_replays']=len(replay[replay.rep==-1])
    logs=[json.loads(line) for line in (ROOT/'EXPERIMENTS.jsonl').read_text().splitlines()]
    assert all('run_id' in row and 'status' in row for row in logs)
    for row in logs:
        if row.get('weight_sha256') and row.get('weight_file'):
            assert digest(ROOT/row['weight_file'])==row['weight_sha256']
    checks['registered_experiments_and_events']=len(logs)
    print(json.dumps(checks,indent=2))


if __name__=='__main__':main()
