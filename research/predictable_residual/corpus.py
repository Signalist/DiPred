"""Extend the fit/selection origins without changing trajectory roles."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from research.residual_20to20.data import CFG, digest, predict_native, roles
from research.residual_research.replay import records
from research.structured_residual.core import Native


def grid(handle):
    x = handle['x'][::2, ::2]
    y = handle['y'][::2, ::2]
    t = handle['t'][:]
    dx, dy, dt = (float(np.median(d)) for d in
                  (np.diff(x, axis=1), np.diff(y, axis=0), np.diff(t)))
    if (not np.allclose(np.diff(x, axis=1), dx) or not np.allclose(np.diff(y, axis=0), dy)
            or not np.allclose(x, x[:1]) or not np.allclose(y, y[:, :1])
            or not np.allclose(np.diff(t), dt, atol=4e-6)):
        raise ValueError(f'Nonuniform physical grid: {handle.filename}')
    return dx, dy, dt


@torch.no_grad()
def stage(raw, output):
    # records verifies role isolation and source prefixes while keeping test unopened.
    records(raw, test=False)
    output.mkdir(parents=True, exist_ok=True)
    native = Native()
    provenance = {'native': native.provenance(), 'origin_stride': 40, 'roles': {}}
    for role in ('fit', 'selection'):
        folder = output / role
        folder.mkdir(exist_ok=True)
        provenance['roles'][role] = {}
        for row in roles()[role]:
            path = folder / (Path(row['file']).stem + '.pt')
            if not path.exists():
                with h5py.File(raw / row['file'], 'r') as handle:
                    spacing = grid(handle)
                    fields = np.stack([handle[key][:, ::2, ::2] for key in ('u', 'v')])
                starts = sorted(set(range(0, row['frames'] - 39, 40)) | set(CFG[f'{role}_starts']))
                windows = torch.from_numpy(np.stack([fields[:, s:s + 40] for s in starts])).float()
                if not torch.isfinite(windows).all():
                    raise ValueError(row['file'])
                history, truth = windows.split(20, dim=2)
                forecast = predict_native(native, history.cuda()).cpu()
                temporary = path.with_suffix('.tmp')
                torch.save({'history': history.contiguous(), 'truth': truth.contiguous(),
                            'base': forecast, 'starts': starts, 'record': row, 'grid': spacing}, temporary)
                temporary.replace(path)
            provenance['roles'][role][row['file']] = digest(path)
            print(role, row['file'], flush=True)
    (output / 'corpus.json').write_text(json.dumps(provenance, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    stage(args.raw, args.output)


if __name__ == '__main__':
    main()
