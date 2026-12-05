"""Fixed physical-velocity comparisons on an issued cache, with no label access in prediction."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from common import legal
from fit_state import device
from law import Law
from state_data import file_hash
from external_data import CACHE, ROOT
from campaign_tables import paired
from mean.mean_model import restore
from coordinates import load_point
from score_locked_panel import point_rows

sys.path.insert(0,str(ROOT/'utility'))
from issue_basis import Directions
from utility_issue import UtilityReadout


class FixedPoints:
    def __init__(self):
        self.prior=Law('separable')
        self.proposal=Directions()
        self.seed_models={}
        for seed in [42,43,44]:
            self.seed_models[seed]={
                'biv':restore('biv',seed,2250),
                'standard':restore('standard',seed,'selected' if seed==42 else 2250),
                'standard_noscale':restore('standard_noscale',seed,2250),
                'evolution':UtilityReadout('evolution','wide',seed),
                'kinematic':UtilityReadout('kinematic','wide',seed),
                'directions':UtilityReadout('original_directions','wide',seed)}
        self.coordinate={a:load_point(a) for a in ['fixed','coordinate','weighted','coordinate_physical']}

    def __call__(self,x,b,v):
        z=legal(x,b,v); w,s=self.proposal(z)
        fields={'strong':v,'native':b,'wide_fixed8':v+w}
        for seed,nets in self.seed_models.items():
            for name,net in nets.items():
                increment=net.location(z,s) if hasattr(net,'location') else net(z,w,s)
                fields[f'{name}_{seed}']=v+increment
        for name,net in self.coordinate.items():fields['coord_'+name]=v+net(z)
        return fields


@torch.inference_mode()
def run(phase):
    device();models=FixedPoints();records=[]
    for r in json.loads((ROOT/f'{phase}_cache.json').read_text())['records']:
        f=CACHE/phase/r['cache'];assert file_hash(f)==r['sha256']
        d=torch.load(f,map_location='cuda')
        fields=models(d['x'],d['b'],d['v'])
        fields.update(simple=d['simple'],linear=d['linear'])
        meta=[dict(split=r['domain'],group=r['group'],file=r['file'],origin=o) for o in r['origins']]
        for name,pred in fields.items():records.extend(point_rows(meta,name,pred,d['y'],d['v']))
    out=pd.DataFrame(records);out.to_csv(ROOT/f'{phase}_additional_points.csv.gz',index=False)
    compare(out,phase)


def compare(d,phase):
    names=['biv','standard','standard_noscale','evolution','kinematic','directions']
    pooled=[d[d.arm.isin([f'{name}_{s}' for s in [42,43,44]])].assign(arm=name) for name in names]
    joined=pd.concat([d,*pooled]);rows=[]
    for domain,data in joined.groupby('split'):
        for keys in ['file','group']:
            for metric in ['mse','dynamic','mean_field','lag1','lag4']:
                arr=data.groupby(['file','group','arm'])[metric].mean().reset_index().groupby([keys,'arm'])[metric].mean().unstack()
                for arm in ['biv','standard','standard_noscale','evolution','coord_coordinate','coord_weighted','coord_coordinate_physical']:
                    for baseline in ['strong','native','simple','linear','standard','biv','wide_fixed8','directions','kinematic','coord_fixed','coord_weighted']:
                        if arm!=baseline:rows.append(dict(split=domain,unit=keys,metric=metric,arm=arm,baseline=baseline,**paired(arr[arm],arr[baseline])))
    pd.DataFrame(rows).to_csv(ROOT/f'{phase}_additional_pairs.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['confirm','reserve']);run(p.parse_args().phase)
