"""Calibrate lead-dependent residual amplitude on five historical selection tracks."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from research.residual_20to20.data import CFG, digest
from research.residual_20to20.run import load_model
from research.structured_residual.core import SOURCE_PROTOCOL, configure, correction
from .aggregate import paired
from .replay import scores

BANDS = ((0, 5), (5, 10), (10, 20))


def optimal(a, q):
    return np.clip(a / np.maximum(q, 1e-30), 0., 1.)


@torch.no_grad()
def calibrate(cache, output):
    configure()
    selection_path = cache / 'selection.pt'
    selection = torch.load(selection_path, map_location='cuda')
    models, checksums = {}, {}
    for seed in CFG['seeds']:
        path = cache / 'archive' / 'trained' / str(seed) / 'C0' / 'model.pt'
        models[f'{seed}/C0'] = load_model(path, 'cuda')
        checksums[str(seed)] = digest(path)
    result = scores(models, selection['history'], selection['base'], selection['truth'])
    coefficients = {}
    for seed in CFG['seeds']:
        prefix = f'{seed}/C0'
        cross = result[prefix + '/alignment']
        energy = result[prefix + '/energy']
        global_scale = float(optimal(cross.mean(dtype=np.float64), energy.mean(dtype=np.float64)))
        per_lead = np.zeros(20)
        for first, end in BANDS:
            ca = cross[:, first:end].mean(dtype=np.float64)
            qe = energy[:, first:end].mean(dtype=np.float64)
            per_lead[first:end] = optimal(ca, qe)
        coefficients[str(seed)] = {'constant': global_scale, 'lead': per_lead.tolist()}
    record = {'selection_sha256': digest(selection_path), 'weights_sha256': checksums,
              'bands_one_based': [[i+1, j] for i,j in BANDS], 'coefficients': coefficients,
              'cases': selection['cases'], 'calibration': 'analytic min physical MSE subject to 0 <= alpha <= 1',
              'source_sha256': digest(Path(__file__))}
    if output.exists():
        if json.loads(output.read_text()) != record:
            raise ValueError('Different coefficient freeze already exists')
    else:
        output.write_text(json.dumps(record, indent=2) + '\n')


def evaluate(cache, frozen, output):
    records = json.loads(SOURCE_PROTOCOL.read_text())['records']['test']
    receipt = json.loads(frozen.read_text())
    coeffs = receipt['coefficients']
    result = {name: [] for name in ('Native', 'SimpleRes', 'GlobalScale', 'LeadScale')}
    for row in records:
        with np.load(cache / 'historical-test' / Path(row['file']).with_suffix('.npz')) as archive:
            origin = np.arange(row['frames']-39)
            if not np.array_equal(origin, archive['starts']):
                raise ValueError(f'Incomplete score coverage for {row["file"]}')
            base = archive['Native'].astype(np.float64)
            result['Native'].append(base.mean(0))
            values = {name: [] for name in ('SimpleRes', 'GlobalScale', 'LeadScale')}
            for seed in CFG['seeds']:
                name = f'{seed}/C0'
                q = archive[name+'/energy'].astype(np.float64)
                a = archive[name+'/alignment'].astype(np.float64)
                values['SimpleRes'].append(archive[name].mean(0, dtype=np.float64))
                if not np.allclose(base - 2*a + q, archive[name], atol=1e-8, rtol=1e-5):
                    raise ValueError(f'Correction energy identity failed for {row["file"]}/{seed}')
                for method, key in [('GlobalScale','constant'), ('LeadScale','lead')]:
                    alpha = np.broadcast_to(coeffs[str(seed)][key], (20,))[None, :, None]
                    values[method].append((base - 2*alpha*a + alpha**2*q).mean(0))
            for name, fields in values.items():
                result[name].append(np.stack(fields).mean(0))
    scores = {name: np.asarray(items) for name, items in result.items()}
    report = []
    for method, reference in [('SimpleRes','Native'), ('GlobalScale','SimpleRes'),
                              ('LeadScale','SimpleRes'), ('LeadScale','GlobalScale'), ('LeadScale','Native')]:
        for left, right in [(1, 20)] + [(i, i) for i in range(1, 21)]:
            a = scores[reference][:,left-1:right].mean((1,2))
            b = scores[method][:,left-1:right].mean((1,2))
            gain, lo, hi = paired(a, b)
            report.append(dict(method=method, reference=reference, lead_start=left, lead_end=right,
                               mse=b.mean(), reference_mse=a.mean(), gain_pct=gain, lower95=lo, upper95=hi,
                               better_tracks=int((b<a).sum()), tracks=len(a)))
    pd.DataFrame(report).to_csv(output, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('frozen', type=Path)
    parser.add_argument('--evaluate', type=Path)
    args = parser.parse_args()
    if args.evaluate:
        evaluate(args.cache, args.frozen, args.evaluate)
    else:
        calibrate(args.cache, args.frozen)


if __name__ == '__main__':
    main()
