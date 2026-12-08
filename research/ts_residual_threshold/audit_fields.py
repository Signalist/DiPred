"""Verify archived stopped fields against raw measured windows on CPU, after issue."""
import argparse
from contextlib import ExitStack

import h5py
import numpy as np
import pandas as pd

from research.revealed_residual_ts.data import CACHE, RAW, field
from .data import ARCHIVE, HERE, RESULT, ROLES, SEEDS, digest, groups, read
from .experiment import SLOTS, run_id


def audit(role, seed):
    cutoffs = read(HERE/'thresholds.json')['epsilon_physical']
    counts = {e:0 for e in cutoffs}
    errors = {e:np.zeros(3) for e in cutoffs}
    tables = {}
    for e in cutoffs:
        p = RESULT/run_id(e)/f'{role}-{seed}-draws.csv.gz'
        tables[e] = pd.read_csv(p,float_precision='round_trip').set_index(['window','draw','file'])
    raw_root = CACHE/'issued'/'fixed'/role/'42'
    for group, (origin,n,files) in enumerate(groups(role)):
        with ExitStack() as stack:
            h5 = [stack.enter_context(h5py.File(RAW/f,'r')) for f in files]
            raw = [np.load(raw_root/(f+'.npy'),mmap_mode='r') for f in files]
            for j in range(1,n):
                dirs = {e:ARCHIVE/run_id(e)/role/str(seed)/str(group)/str(j+1) for e in cutoffs}
                # All thresholds must have sealed receipts before opening verification labels.
                for e,folder in dirs.items():
                    receipt = read(folder/'issue.json')
                    assert receipt['epsilon']==e and receipt['files']==files and receipt['window']==j+1
                    if digest(folder/'fields.npy')!=receipt['archive_sha']:
                        raise ValueError(f'Damaged publication {folder}')
                h = np.stack([field(f,origin+j*20).numpy() for f in h5])
                y = np.stack([field(f,origin+(j+1)*20).numpy() for f in h5]).astype('d')
                past = (h-np.stack([a[j-1,0] for a in raw])).astype('d')
                b = np.stack([a[j,0] for a in raw])
                idx = pd.MultiIndex.from_product([[j+1],range(4),files],names=['window','draw','file'])
                for e,folder in dirs.items():
                    arr = np.load(folder/'fields.npy',mmap_mode='r')
                    arr = arr.reshape(len(SLOTS),4,len(files),*h.shape[1:])
                    pred = arr[SLOTS.index('threshold_forecast')]
                    np.testing.assert_array_equal(arr[SLOTS.index('threshold_correction')]+b,pred)
                    ph = arr[SLOTS.index('threshold_history')].astype('d')
                    past_mse = np.square(ph-past).mean(axis=(2,3,4,5)).ravel()
                    future = np.square(pred.astype('d')-y).mean(axis=(3,4,5)).reshape(-1,2)
                    observed = np.column_stack([past_mse,future])
                    registered = tables[e].loc[idx,['stop_history_mse','threshold_u','threshold_v']].to_numpy()
                    np.testing.assert_allclose(observed,registered,rtol=1e-12,atol=1e-16)
                    errors[e] = np.maximum(errors[e],np.abs(observed-registered).max(axis=0))
                    counts[e] += len(idx)
    return [dict(role=role,seed=seed,epsilon=e,paths=counts[e],max_abs_history=errors[e][0],
                 max_abs_future_u=errors[e][1],max_abs_future_v=errors[e][2],
                 exact_raw_plus_correction=True) for e in cutoffs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--roles',nargs='+',choices=ROLES,default=ROLES)
    parser.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    args = parser.parse_args()
    for role in args.roles:
        for seed in args.seeds:
            rows = audit(role,seed)
            out = RESULT/'physical-audit'
            out.mkdir(exist_ok=True)
            pd.DataFrame(rows).to_csv(out/f'{role}-{seed}.csv',index=False)
            print(role,seed,sum(r['paths'] for r in rows),'verified',flush=True)


if __name__ == '__main__':
    main()
