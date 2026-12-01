"""Production entry point using the source-frozen schedule or the frozen source model selection."""
import argparse
import json
import numpy as np
import torch
from reliability.backbone import configure
from .data import OUT,SEEDS
from .deploy import Forecast

def predictor(domain,seed=42,profile='handoff'):
    if domain not in ('station','forced') or seed not in SEEDS:raise ValueError('unknown source domain or seed')
    if profile=='handoff':
        arm='widesmooth'
    elif profile=='source_selected':
        cfg=json.loads((OUT/'freeze.json').read_text())
        arm=cfg['source_selection'][domain][0]
    else:raise ValueError('unknown deployment profile')
    return Forecast(domain,seed,arm)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--domain',choices=['station','forced'],required=True)
    p.add_argument('--profile',choices=['handoff','source_selected'],default='handoff')
    p.add_argument('--seed',type=int,choices=SEEDS,default=42)
    p.add_argument('--horizon',type=int,default=1200)
    p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();configure()
    x=torch.from_numpy(np.load(a.input,allow_pickle=False)).float().cuda()
    if not torch.isfinite(x).all():raise ValueError('nonfinite input measurement')
    net=predictor(a.domain,a.seed,a.profile)
    np.save(a.output,net(x,a.horizon).cpu().numpy())
