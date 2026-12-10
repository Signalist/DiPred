"""Decompose archived SimpleRes gain over Fourier bands and physical regions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from research.residual_20to20.data import CFG, load
from research.residual_20to20.run import load_model
from research.structured_residual.core import configure, correction
from .aggregate import paired


def diagnostics(res, estimate, truth, case, lead):
    height, width = res.shape[-2:]
    radius = np.hypot(np.fft.fftfreq(height)[:, None], np.fft.fftfreq(width)[None, :])
    residual = np.fft.fft2(res, axes=(-2, -1), norm='ortho')
    predicted = np.fft.fft2(estimate, axes=(-2, -1), norm='ortho')
    du_dy, du_dx = np.gradient(truth[:, :, 0], axis=(-2, -1))
    dv_dy, dv_dx = np.gradient(truth[:, :, 1], axis=(-2, -1))
    shear = np.sqrt(du_dy**2 + du_dx**2 + dv_dy**2 + dv_dx**2)
    active = shear >= np.quantile(shear, .9, axis=(-2, -1), keepdims=True)

    def region(r, p, mask, space):
        cross = (np.conj(r) * p).real
        return {'base': np.where(mask, np.abs(r)**2, 0).mean((-3, -2, -1)),
                'alignment': np.where(mask, cross, 0).mean((-3, -2, -1)),
                'energy': np.where(mask, np.abs(p)**2, 0).mean((-3, -2, -1)),
                'area': np.broadcast_to(mask, r.shape).mean((-3, -2, -1)) if space else 1.}

    rows = []
    for name, mask in [('low', radius < .0625), ('mid', (radius >= .0625) & (radius < .1875)),
                       ('high', radius >= .1875), ('shear_top10', active[:, :, None]),
                       ('shear_complement', (~active)[:, :, None])]:
        frequency = name in ('low', 'mid', 'high')
        values = region(residual, predicted, mask, False) if frequency else region(res, estimate, mask, True)
        data = {key: np.broadcast_to(item, res.shape[:2]).ravel() for key, item in values.items()}
        table = pd.DataFrame({**data, 'file': case, 'lead': lead, 'band': name})
        table['corrected'] = table['base'] - 2*table['alignment'] + table['energy']
        rows.append(table)
    return pd.concat(rows, ignore_index=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('cache', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    configure()
    x, cases = load(args.data, 'assessment', 'cuda')
    receipt = Path('research/residual_20to20/results/assessment.json')
    if cases != json.loads(receipt.read_text())['cases']:
        raise ValueError('Assessment indexing differs from publication')
    initial, truth = x.split(20, dim=2)
    raw = args.cache / 'archive'
    residual = torch.load(raw / 'assessment_residual.pt', map_location='cuda')
    baseline = truth - residual
    as_numpy = lambda field: field.cpu().numpy().transpose(0, 2, 1, 3, 4)
    ys, rs = as_numpy(truth), as_numpy(residual)
    ids = np.repeat([c['file'] for c in cases], 20)
    lead = np.tile(np.arange(1, 21), len(cases))
    output = []
    for seed in CFG['seeds']:
        model, mean, scale = load_model(raw / 'trained' / str(seed) / 'C0' / 'model.pt', 'cuda')
        estimate = correction(model, initial, initial, baseline, mean, scale)
        table = diagnostics(rs, as_numpy(estimate), ys, ids, lead).assign(seed=seed)
        output.append(table)
    rows = pd.concat(output, ignore_index=True)
    rows.to_csv(args.output / 'simple_spatial_attribution.csv.gz', index=False,
                compression={'method': 'gzip', 'mtime': 0})
    report = []
    for label in rows.band.unique():
        data = rows[rows.band == label]
        for lead in (-1, *range(1, 21)):
            part = data if lead == -1 else data[data.lead == lead]
            tracks = part.groupby('file')[['base','alignment','energy','corrected','area']].mean()
            gain, lo, hi = paired(tracks.base.to_numpy(), tracks.corrected.to_numpy())
            report.append(dict(band=label, lead=lead, **tracks.mean().to_dict(),
                               gain_pct=gain, lower95=lo, upper95=hi, files=len(tracks)))
    pd.DataFrame(report).to_csv(args.output / 'simple_spatial_attribution_paired.csv', index=False)


if __name__ == '__main__':
    main()
