"""Prespecified cadence intervention using the same physical acquisitions and frozen heads."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
SCOPE = HERE.parent
REVERSE = SCOPE / 'reverse_observer'
NTNU = SCOPE / 'cohorts' / 'ntnu'
RECOVERY = NTNU / 'transfer_recovery'
sys.path[:0] = [str(REVERSE), str(SCOPE), str(NTNU), str(RECOVERY)]
from fresh_score import NewSuite
from coordinate_transport import local_ranges
from recover import inventory
import range_zip
import velocity_sources as raw
from new_panel import iteration, verified
from panel_data import Native, LinearStageRelease, CHECKPOINT, restored, load_one, WEIGHTS, predict_cached, acquire, unpack, UNIT
from fit_state import device
from physical_metrics import rows as physical_metrics
from state_data import digest, file_hash

BOUNDARIES = {'ntnu': (149, 579), 'meshgraphnets': (139,459)}
METHODS = ('native', 'simple', 'simple_refit', 'strong', 'plain_strong_900',
           'mix_expanded_logit', 'fforma6', 'obs_expanded_signed_42_1200',
           'obs_expanded_history_42_1200', 'spatial_signed_42_1200',
           'spatial_none_42_1200', 'spatial_absolute_42_1200', 'spatial_history_42_1200',
           'phase_time_42_900', 'phase_direct_42_900', 'phase_time_history_42_900')


def tasks(role):
    return [(b, s, b + s*np.arange(-19,21)) for b in BOUNDARIES[role] for s in (1,2,3)]


def wave_reader(records):
    assert all(r['complete_crc'] for r in inventory())
    range_zip.bounded = local_ranges(records)

    def open_record(record, indices):
        folder = raw.RAW / Path(record['file']).stem
        members = record['members']
        url = 'https://dataverse.no/api/access/datafile/' + str(record['file_id'])
        size = record['file_bytes']
        xy = [raw.strict_mat(url, size, members[k], k) for k in 'XY']
        limits = json.loads((NTNU/'sampling_protocol.json').read_text())['ntnu']['roi']
        wx, wy = [raw.weights(axis,limits[0][i],limits[1][i],cells)
                  for i,(axis,cells) in enumerate(zip(xy,(64,32)))]
        fields = []
        for key in 'UV':
            a = loadmat(folder/(key+'.mat'),variable_names=[key])[key]
            assert list(a.shape)==record['shape_y_x_t']
            fields.append(a[:,:,indices])
        observed = {}
        for i,t in enumerate(indices):
            vel = [a[:,:,i] for a in fields]
            ok = np.isfinite(vel[0]) & np.isfinite(vel[1])
            coverage = wy@ok.astype('float64')@wx.T
            minimum = float(coverage.min())
            field = None
            if minimum >= .5:
                field = np.stack([wy@np.where(ok,a,0)@wx.T/coverage for a in vel]).astype('float32')
            observed[int(t)] = (field,minimum)
        return observed
    return open_record


def mesh_reader(record, _):
    origins = [b-57+k for b in BOUNDARIES['meshgraphnets'] for k in (0,40,80)]
    windows, checks = raw.mesh({**record,'origins':origins})
    assert len(windows)==len(checks)==len(origins) and all(r['keep'] for r in checks)
    return {o+k:(values[:,k],1.0) for o,values in zip(origins,windows) for k in range(40)}


@torch.inference_mode()
def run(role):
    assert (REVERSE/f'{role}_point.csv.gz').exists()
    device()
    binding = verified(role)
    suite = NewSuite([(a,42,1200) for a in ('signed','none','absolute','history')])
    native, direct, linear, simple = Native(),restored('direct_long',42),LinearStageRelease(),load_one('simple',42)
    nm = torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
    registered = {rs[0]['file']:(a,y,rs) for a,y,rs in iteration(role)}
    if role == 'ntnu':
        records=json.loads((NTNU/'reservation.json').read_text())['records']
        read=wave_reader(records)
    else:
        records=json.loads((NTNU/'mesh_reservation.json').read_text())['selected']
        read=mesh_reader
    obs_units = .01 if role=='meshgraphnets' else 1/15
    comparisons = tasks(role)
    out=[];coverage=[]
    for record in records:
        name=record['file'] if role=='ntnu' else f"cylinder_flow_test_{record['record']:03d}"
        pv,yt,rr=registered[name]
        wanted=np.unique(np.concatenate([p for _,_,p in comparisons]+([np.arange(q['origin'],q['origin']+40) for q in rr] if role=='ntnu' else [])))
        samples=read(record,wanted)
        if role=='ntnu':
            for j,row in enumerate(rr):
                a=torch.from_numpy(np.stack([samples[k][0] for k in range(row['origin'],row['origin']+40)],axis=1))
                assert torch.equal(a,torch.cat((pv['x'][j],yt[j]),1))
        packed=[]; kept=[]
        for b,s,array in comparisons:
            vv,cc=zip(*(samples[i] for i in array))
            record=dict(rr[0],boundary=b,rate=s,base_dt=obs_units,dt=s*obs_units,origin=int(array[0]),raw_first=float(array[0]*obs_units),raw_boundary=b*obs_units,raw_last=float(array[-1]*obs_units))
            valid=all(v is not None for v in vv)
            coverage.append(dict(record,minimum_measured_area=min(cc),keep=valid))
            if valid:
                packed.append(np.stack(vv,axis=1));kept.append(record)
        if not kept:
            continue
        v=torch.from_numpy(np.stack(packed)).cuda()
        x,y=v[:,:,:20].contiguous(),v[:,:,20:].contiguous()
        b,f,l,count=acquire(native,x,linear)
        assert count==4*len(x)
        direct_v=b+UNIT*unpack(direct((f-nm['mean'])/nm['scale'])[0])
        simple_v=predict_cached(simple,native,x,b)
        for j,record in enumerate(kept):
            args=dict(x=x[j:j+1],b=b[j:j+1],v=direct_v[j:j+1],linear=l[j:j+1],simple=simple_v[j:j+1])
            forecasts,_=suite.forward(args,j)
            record.update(x_sha=digest(args['x']),y_sha=digest(y[j:j+1]),denoises=4)
            for arm in METHODS:
                out+=physical_metrics([record],arm,forecasts[arm],y[j:j+1],forecasts['fforma6'])
        print(role,name,len(kept),count,flush=True)
    pd.DataFrame(coverage).to_csv(HERE/f'{role}_coverage.csv',index=False)
    pd.DataFrame(out).to_csv(HERE/f'{role}_leads.csv.gz',index=False)
    ident=dict(model_binding=binding,frozen_backbone=file_hash(CHECKPOINT),source_registered=file_hash(NTNU/f'{role}_cache.json'),
               code=file_hash(Path(__file__)),coverage=len(coverage),issued=sum(r['keep'] for r in coverage),arm_count=len(METHODS))
    (HERE/f'{role}_issue.json').write_text(json.dumps(ident,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('role',choices=BOUNDARIES)
    run(p.parse_args().role)
