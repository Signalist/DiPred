"""Exploratory matched controls following first external panel use. No external training."""
import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch
from common import legal
from fit_state import device
from state_data import file_hash
from transfer import CACHE,ROOT,point_metrics
from campaign_tables import pairs


@torch.inference_mode()
def run():
    device()
    sys.path.insert(0,os.environ.get('DIPRED_FINE_IMPL',str(ROOT)))
    from fine_point import load_fine
    arms=['aware_fine','aware_physical','fine_time','coarse_time','physical_time']
    models={arm:load_fine(arm,42) for arm in arms}
    records=[];ids={}
    for arm,m in models.items():
        ids[arm]=file_hash(Path(sys.path[0])/f'fine_{arm}_42.pt')
    for j,r in enumerate(json.loads((ROOT/'transfer_cache.json').read_text())['rows']):
        p=CACHE/r['cache'];assert file_hash(p)==r['sha256']
        d=torch.load(p,map_location='cuda')
        z=legal(d['x'],d['b'],d['v'])
        meta=[dict(split=r['domain'],file=r['file'],origin=o,reference='dipred_direct') for o in r['origins']]
        for name,m in models.items():
            records+=point_metrics(meta,name,d['v']+m(z,d['f']),d['y'],d['v'])
    df=pd.DataFrame(records)
    df.to_csv(ROOT/'post_panel_point.csv.gz',index=False)
    comparison=[('aware_fine','aware_physical'),('fine_time','coarse_time'),('fine_time','physical_time')]
    tabs=[pairs(df,['split','reference'],metric,comparison) for metric in ['mse','mean_field','dynamic']]
    pd.concat(tabs).to_csv(ROOT/'post_panel_pairs.csv',index=False)
    (ROOT/'post_panel_weights.json').write_text(json.dumps(ids,indent=2)+'\n')


if __name__=='__main__':run()
