"""Predict directly from a physical 20-frame observation using a frozen arm."""
import argparse
import json
from pathlib import Path

import torch

from research.residual_20to20.data import digest
from research.structured_residual.core import Native
from .probes import gate_apply, old_models, original
from .protocol import CALIBRATION
from .train import SEEDS, reopen


@torch.no_grad()
def predict(history, cache, run, role, seed, device):
    if history.ndim != 5 or history.shape[1:] != (2,20,32,64) or len(history) == 0:
        raise ValueError('Expected a physical u/v tensor shaped [batch,2,20,32,64]')
    history = history.to(device=device,dtype=torch.float32)
    if not torch.isfinite(history).all():
        raise ValueError('Observation contains nonfinite velocities')
    lock = json.loads((run/'freeze.json').read_text())
    frozen = lock['checksums']
    native = Native(device)
    b = native(history)
    name = lock.get(role,role)
    if role == 'M0':
        c = torch.zeros_like(b)
    elif role in ('M1','M2') or name.startswith('gate_'):
        weight = cache/'archive'/'trained'/str(seed)/'C0'/'model.pt'
        if digest(weight) != frozen[f'old/{seed}']:
            raise ValueError('Published C0 weight mismatch')
        c = original(old_models(cache,device)[seed])(history,b)
        if role == 'M2':
            if digest(CALIBRATION) != frozen['shrinkage_freeze.json']:
                raise ValueError('Published shrinkage freeze mismatch')
            alpha = json.loads(CALIBRATION.read_text())['coefficients'][str(seed)]['constant']
            c = c*alpha
        elif name.startswith('gate_'):
            settings = run/'probes.json'
            if digest(settings) != frozen['probes.json']:
                raise ValueError('Gate freeze mismatch')
            probe = json.loads(settings.read_text())
            gate = name[5:]
            c = gate_apply(gate,probe['gates'][str(seed)][gate],history,b,c,probe['spacing'])
    else:
        relative = f'models/{name}-{seed}.pt'
        if digest(run/relative) != frozen[relative]:
            raise ValueError('Corrector weight mismatch')
        c = reopen(run/relative,device)(history,b)
    return dict(base=b.cpu(),correction=c.cpu(),corrected=(b+c).cpu(),role=role,seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('observed','cache','run','output'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--arm', choices=tuple(f'M{i}' for i in range(6)),default='M5')
    parser.add_argument('--seed',type=int,choices=SEEDS,default=42)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    history=torch.load(args.observed,map_location='cpu')
    if not isinstance(history,torch.Tensor):
        raise ValueError('Supply one tensor containing only the observed physical history')
    torch.save(predict(history,args.cache,args.run,args.arm,args.seed,args.device),args.output)


if __name__=='__main__':
    main()
