"""End-to-end single-release costs and actual checkpoint/library sizes for the airfoil deployment."""
import argparse
import gc
import json
import time

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, Native, fields, records
from long_piv import backbone as fourier
from .data import ROOT
from .local_covariance import bankfile
from .posterior_rollout import Airfoil, FieldPath, FourierBase, baseline, checkpoint, inputs
from .short_response import asset
from wake_audit.evaluate import configure


def costs(primary, op):
    home=ROOT.parent
    frozen=CHECKPOINT if op=='dipred' else fourier.path('naca',42)
    flat=[home/'models/flow_templates.pt',home/'models/analogsplit_s20_seed42_r1.pt',home/'models/analogdiagonal_s20_seed42_r1.pt']
    head=home/'residual_evolution/weights/A_42.pt'
    flat.append(head if head.is_file() else home/'spatial_subspace/weights/A_42.pt')
    extra=[bankfile('ordered'),checkpoint(primary,42)]
    if 'fixed' in primary and 'coherent' in primary:
        extra.append(ROOT/'weights/prefix_global_gain.pt')
    if primary.startswith('wave_'):
        extra.append(asset('ordered',42))
    return {'native':[frozen],'flat':[frozen]+flat,primary:[frozen]+flat+extra}


@torch.inference_mode()
def run(primary):
    tracks=records('development')
    chosen={r['re']:r for r in tracks}
    samples=[fields([dict(r,start=0)],0,20) for r in chosen.values()]
    results=[]
    archives={}
    for op in ['dipred','foil_fno']:
        paths=costs(primary,op)
        archives[op]={m:{str(p.name):p.stat().st_size for p in fs} for m,fs in paths.items()}
        for name in ['native','flat',primary]:
            torch.cuda.synchronize()
            start=time.perf_counter()
            if name=='native':
                backbone=Native() if op=='dipred' else fourier.load('naca',42)
                def forecast(x,H):
                    h=x
                    parts=[]
                    for _ in range(H//20):
                        h=backbone(h.contiguous());parts.append(h)
                    return torch.cat(parts,dim=2)
            else:
                base=FieldPath('dipred') if op=='dipred' else FourierBase(42)
                if name=='flat':
                    def forecast(x,H):
                        return baseline(base,x,H,'flat')
                else:
                    model=Airfoil(base,inputs(),primary)
                    gains=torch.load(checkpoint(primary,42),map_location='cuda')['w']
                    def forecast(x,H):
                        return model.forecast(x,H,gains)
            torch.cuda.synchronize()
            load_time=time.perf_counter()-start
            for H in [200,840]:
                for x in samples:
                    forecast(x,H)
                torch.cuda.synchronize()
                allocated=torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                times=[]
                for _ in range(4):
                    for x in samples:
                        torch.cuda.synchronize();start=time.perf_counter()
                        forecast(x,H)
                        torch.cuda.synchronize()
                        times.append(1000*(time.perf_counter()-start))
                results.append(dict(operator=op,arm=name,horizon=H,batch=1,repeats=len(times),p50_ms=np.median(times),
                                    p90_ms=np.quantile(times,.9),gpu=torch.cuda.get_device_name(),torch=torch.__version__,
                                    constructor_seconds=load_time,loaded_at_warmup=allocated,
                                    extra_peak_bytes=torch.cuda.max_memory_allocated()-allocated,
                                    unique_deploy_asset_bytes=sum(archives[op][name].values())))
            del forecast
            if name=='native':
                del backbone
            else:
                del base
                if name!='flat':
                    del model,gains
            gc.collect();torch.cuda.empty_cache()
    out=ROOT/'results/cost'
    pd.DataFrame(results).to_csv(out/'selected_airfoil.csv',index=False)
    (out/'selected_airfoil_assets.json').write_text(json.dumps(archives,indent=2)+'\n')
    fixed=torch.load(checkpoint(primary,42),map_location='cpu')
    timing={'condition_bank':torch.load(bankfile('ordered'),map_location='cpu')['seconds'],
            'joint_gain_fit_seconds':fixed['seconds'],'gain_fit_arms':fixed['modes'],
            'complete_DiPred_pretraining_and_data_ingestion_seconds':'not present in the packaged checkpoint',
            'FNO_training_seconds':json.loads((ROOT.parent/'long_piv/results/train_fno_naca_42.json').read_text())['training_seconds']}
    if primary.startswith('wave_'):
        timing['ordered_and_unordered_pulse_fit_seconds']=torch.load(asset('ordered'),map_location='cpu')['seconds']
    (out/'selected_airfoil_fit.json').write_text(json.dumps(timing,indent=2)+'\n')
    print(pd.DataFrame(results)[['operator','arm','horizon','p50_ms','unique_deploy_asset_bytes']].to_string(index=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--primary')
    a=p.parse_args()
    configure('cuda')
    primary=a.primary or json.loads((ROOT/'results/airfoil_development_choice.json').read_text())['primary']
    run(primary)
