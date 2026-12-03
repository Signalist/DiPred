"""Freeze matched validation selections before opening the development role."""
import argparse

import numpy as np
import pandas as pd

from ..dy_residual.data import digest, read_json, save_json
from ..dy_residual.evaluate import benchmark, calls, score_model
from ..structured_residual.core import Native
import torch
from ..dy_residual.train import load_model
from .common import DEVICE, ARMS, CFG, HERE, OUT, dataset, schedule, setup


def freeze(protocol):
    locks = {}
    for seed in CFG['seeds']:
        folder = OUT/protocol/str(seed)
        receipt = read_json(folder/'training.json')
        for arm in ARMS:
            item = receipt['methods'][arm]
            best = min(item['candidates'],key=lambda x:(x[1],x[0]))
            assert [x[0] for x in item['candidates']] == CFG['candidates']
            assert best[0] == item['selected_step']
            assert digest(folder/(arm+'.pt')) == item['sha256']
        locks[str(seed)] = dict(training=digest(folder/'training.json'),
                                fixed_1200={arm:digest(folder/(arm+'-1200.pt')) for arm in ARMS})
    sources = {name:digest(HERE/name) for name in ('protocol.json','fit.py','common.py','decision.py','score.py','rounds.py')}
    return dict(protocol=protocol,source_sha256=sources,seeds=locks)


def score(protocol):
    output = OUT/protocol
    lock = read_json(output/'lock.json')
    assert lock == freeze(protocol)
    rows, costs, stages, fixed_rows = [],[],[],[]
    for role in ('fit','selection','assessment'):
        values,cases = dataset(protocol,role)
        if role=='assessment':
            native = Native(device=DEVICE)
            with torch.no_grad():
                native_timing = benchmark(native,(values[0][:2],),DEVICE)
            save_json(output/'native-cost.json',dict(device=DEVICE,denoiser_calls=4,corrector_calls=0,
                      parameters=sum(p.numel() for p in native.parameters()),**native_timing))
        for seed in CFG['seeds']:
            folder = output/str(seed)
            receipt = read_json(folder/'training.json')
            for arm in ('Native',*ARMS):
                if arm == 'Native':
                    error = (values[1]-values[2]).square().mean((-2,-1)).transpose(1,2).cpu().numpy()
                else:
                    model,mean,scale = load_model(folder/(arm+'.pt'),arm,DEVICE)
                    error,timing = score_model(model,values,mean,scale,schedule(arm),DEVICE,role=='assessment')
                    train = receipt['methods'][arm]
                    if role=='selection':
                        expected = min(x[1] for x in train['candidates'])
                        np.testing.assert_allclose(error.mean(dtype=float),expected,rtol=1e-5)
                    if timing:
                        cost = dict(seed=seed,arm=arm,params=train['parameters'],total_seconds=train['seconds'],
                                    total_windows=train['windows'],selected_step=train['selected_step'],
                                    **calls(schedule(arm)),ms_per_window=timing['ms_per_window'])
                        costs.append(cost)
                        for index,record in enumerate(train['phase_records']):
                            objective = ('A' if index==0 and arm!='SimpleRes' else
                                         'B' if index==1 and arm.startswith('B-') else 'path')
                            hardware = 'archived-A100' if protocol=='cross' and objective in ('A','B') else DEVICE
                            stages.append(dict(seed=seed,arm=arm,objective=objective,hardware=hardware,steps=record['steps'],
                                               seconds=record['seconds'],windows=record['windows_seen']))
                if role!='fit':
                    final_error = error
                    if arm!='Native' and train['selected_step']!=1200:
                        last,mu,sd = load_model(folder/(arm+'-1200.pt'),arm,DEVICE)
                        final_error,_ = score_model(last,values,mu,sd,schedule(arm),DEVICE,False)
                    for file in sorted(set(c['file'] for c in cases)):
                        ids = [i for i,c in enumerate(cases) if c['file']==file]
                        fixed_rows.append((role,seed,arm,file,final_error[ids].mean(dtype=float),
                                           final_error[ids,-1].mean(dtype=float)))
                for file in sorted(set(c['file'] for c in cases)):
                    ids = [i for i,c in enumerate(cases) if c['file']==file]
                    field = error[ids].mean(axis=0,dtype=np.float64)
                    for t,(u,v) in enumerate(field,1):
                        rows.append((role,seed,arm,file,cases[ids[0]]['group'],t,u,v,(u+v)/2))
    df = pd.DataFrame(rows,columns='role seed arm file re lead u v mse'.split())
    df.to_csv(output/'trajectory-lead.csv.gz',index=False)
    pd.DataFrame(fixed_rows,columns='role seed arm file mse endpoint'.split()).to_csv(
        output/'fixed-1200.csv',index=False)
    pd.DataFrame(costs).to_csv(output/'costs.csv',index=False)
    pd.DataFrame(stages).groupby(['seed','arm','objective','hardware']).sum().to_csv(output/'objective-cost.csv')
    print('scored',protocol,len(df),'trajectory/lead records',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['freeze','score'])
    parser.add_argument('protocol',choices=['cross','same'])
    args = parser.parse_args()
    setup()
    if args.action=='freeze':
        save_json(OUT/args.protocol/'lock.json',freeze(args.protocol))
    else:
        score(args.protocol)
