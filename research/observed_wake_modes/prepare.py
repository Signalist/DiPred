"""Offline oracle and supervised data; never imported by the predictor."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from fit_state import WEIGHTS, load_split, restored, device
from state_data import UNIT, unpack
from modes import ROOT, K, basis_from, coefficients, observations, physical
from flow import Native

ROLES = ('fit', 'source_selection', 'development', 'historical')
CACHE = Path(os.environ.get('DIPRED_MODE_CACHE', '/tmp/dipred-observed-wake-modes'))


def make_records(rows, role, kind, base, rank, metrics):
    values = torch.stack(list(metrics.values()), -1).cpu().numpy()
    return [dict(split=role, basis=kind, base=base, rank=rank, lead=t+1, **row, **dict(zip(metrics, v)))
            for row, seq in zip(rows, values) for t, v in enumerate(seq)]


@torch.inference_mode()
def main():
    device()
    stats = torch.load(WEIGHTS/'normalization.pt', map_location='cuda')
    direct, simple = restored('direct_long',42), restored('simple_fit',42)
    std = Native().std
    CACHE.mkdir(exist_ok=True, parents=True)
    for role in ROLES:
        data = load_split(role)
        train_data = {}
        oracle = []
        for i in range(0,len(data['rows']),16):
            sl = slice(i,i+16)
            x,b,y,raw = [data[k][sl].cuda() for k in ('x','b','y','f')]
            f = (raw-stats['mean'])/stats['scale']
            pred = b + UNIT*unpack(direct(f)[0])
            preds = dict(native=b,direct=pred,simple=b+UNIT*unpack(simple(f)[0]))
            modes = dict(history=basis_from(x,8),native=basis_from(b,8))
            modes['misplaced'] = modes['history'].reshape(len(x),8,2,32,64).roll(32,-1).flatten(2)
            def keep(name, value):
                train_data.setdefault(name,[]).append(value.cpu())
            for name, val in dict(**preds, truth=y).items():
                keep(name,val)
            for kind, q in modes.items():
                for rank in (1,4,8) if kind!='misplaced' else (4,):
                    basis=q[:,:rank].contiguous()
                    bcode=coefficients((b-x.mean(2,keepdim=True))/UNIT,basis)
                    for key, base in preds.items():
                        e=y-base
                        target=coefficients(e/UNIT,basis)
                        d=physical(target,basis)
                        mean=target.mean(-1,keepdim=True)
                        aligned=(target*bcode).sum(1).square()/bcode.square().sum(1).clamp_min(1e-16)
                        energy=target.square().sum(1)*UNIT**2
                        net=(2*e-d)*d
                        saved=net.mean((1,3,4))
                        torch.testing.assert_close(saved,energy,rtol=5e-4,atol=2e-10)
                        metrics=dict(mse=e.square().mean((1,3,4)),oracle_saved=energy,
                                     dynamic_saved=(target-mean).square().sum(1)*UNIT**2,
                                     scalar_saved=aligned*UNIT**2,
                                     left_saved=net[:,:,:,:,:32].mean((1,3,4)),
                                     right_saved=net[:,:,:,:,32:].mean((1,3,4)))
                        oracle.extend(make_records(data['rows'][sl],role,kind,key,rank,metrics))
                basis=q[:,:K].contiguous()
                keep(kind+'_basis',basis)
                keep(kind+'_features',observations(x,b,raw,basis,std))
                keep(kind+'_target',coefficients((y-pred)/UNIT,basis))
            # Pixelwise control uses the same streams, shared network and all pixels.
            keep('pixel_features',observations(x,b,raw,None,std))
        save={k:torch.cat(v) for k,v in train_data.items()}
        save['rows']=data['rows']
        torch.save(save,CACHE/(role+'.pt'))
        pd.DataFrame(oracle).to_csv(ROOT/('oracle_'+role+'.csv.gz'),index=False)
        print(role,'windows',len(save['rows']),'records',len(oracle),flush=True)


if __name__=='__main__':
    main()
