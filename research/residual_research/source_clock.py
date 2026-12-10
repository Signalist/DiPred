"""Verify physical time coordinates and the original backbone exposure ledger."""
import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np

from research.residual_20to20.data import roles
from research.structured_residual.core import SOURCE_PROTOCOL

LEDGER = Path('Corrector-no-gt/wake_audit/results/record_history.csv')


def audit(data):
    with LEDGER.open() as handle:
        exposures = {row['file']: row for row in csv.DictReader(handle)
                     if row['domain'] == 'original_NACA4418'}
    tests = json.loads(SOURCE_PROTOCOL.read_text())['records']['test']
    results = {}
    for role, rows in {**roles(), 'test': tests}.items():
        results[role] = []
        for row in rows:
            name = row['file']
            with h5py.File(data / name, 'r') as handle:
                t = handle['t'][:].astype(float)
                dt = np.diff(t)
                if len(t) != row['frames'] or not np.all(dt > 0) or not np.allclose(dt, .02, atol=4e-6):
                    raise ValueError(f'Unexpected time coordinates in {name}')
                if float(handle['re'][()]) != row['re'] or float(handle['aoa'][()]) != row['aoa']:
                    raise ValueError(f'HDF5 condition does not match protocol: {name}')
                dx = np.diff(handle['x'][::2, ::2], axis=1)
                dy = np.diff(handle['y'][::2, ::2], axis=0)
            old = exposures[name]
            trained = bool(old['backbone_train'])
            if trained != (role in ('fit', 'selection')):
                raise ValueError(f'Backbone fitting exposure mismatch: {name}')
            results[role].append({
                'file': name, 'frames': len(t), 'median_dt': float(np.median(dt)),
                'min_dt': float(np.min(dt)), 'max_dt': float(np.max(dt)),
                'median_grid_dx': float(np.median(dx)), 'median_grid_dy': float(np.median(dy)),
                'backbone_training': old['backbone_train'], 'previous_roles': old['prior_roles']
            })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.data), indent=2) + '\n')


if __name__ == '__main__':
    main()
