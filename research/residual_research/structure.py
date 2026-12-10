"""Measure physical residual structure on aligned replayed 20-frame forecasts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ENERGY_RANKS = (1, 3, 5, 10, 20)
SUBSPACE_RANKS = (1, 3, 5, 10)


def matrices(field):
    # [origin, lead, velocity, y, x]; left coordinates are y in u/v and joint.
    return {'u': field[:, :, 0], 'v': field[:, :, 1],
            'uv': np.concatenate((field[:, :, 0], field[:, :, 1]), axis=-1)}


def spectrum(s):
    power = s**2
    probability = power / np.maximum(power.sum(-1, keepdims=True), np.finfo(power.dtype).tiny)
    cumulative = probability.cumsum(-1).clip(0, 1)
    e = {f'e{k}': cumulative[..., k - 1] for k in ENERGY_RANKS}
    entropy = -(probability * np.log(np.maximum(probability, np.finfo(power.dtype).tiny))).sum(-1)
    return {**e, **{f'relerr{k}': np.sqrt(1 - e[f'e{k}']) for k in ENERGY_RANKS},
            **{f'rank{int(100 * t)}': (cumulative < t).sum(-1) + 1 for t in (.9, .95, .99)},
            'effective_rank': np.exp(entropy), 'sigma1_over_sigma2': s[..., 0] / np.maximum(s[..., 1], 1e-30)}


def continuity(left, right):
    overlaps = left.swapaxes(-1, -2) @ right
    absolute = np.abs(overlaps)
    metrics = {}
    for k in SUBSPACE_RANKS:
        top = absolute[..., :k, :k]
        cosine = np.linalg.svd(overlaps[..., :k, :k], compute_uv=False).clip(0, 1)
        angles = np.degrees(np.arccos(cosine))
        metrics[f'd{k}'] = np.sqrt((1 - cosine**2).mean(-1))
        metrics[f'diag{k}'] = np.diagonal(top, axis1=-2, axis2=-1).mean(-1)
        metrics[f'match{k}'] = top.max(-1).mean(-1)
        metrics[f'maxangle{k}'] = angles.max(-1)
        for j in range(k):
            metrics[f'angle{k}_{j+1}'] = angles[..., j]
    # A bijective assignment distinguishes order changes from shared nearest neighbors.
    for k in (3, 5, 10):
        blocks = absolute[..., :k, :k]
        permutations = np.asarray([linear_sum_assignment(-m)[1] for m in blocks.reshape(-1, k, k)])
        order = permutations.reshape(*blocks.shape[:-2], k)
        metrics[f'assignment{k}'] = np.take_along_axis(blocks, order[..., None], axis=-1)[..., 0].mean(-1)
        metrics[f'reorder{k}'] = (order != np.arange(k)).any(-1).astype(float)
    return overlaps, metrics


def localization(field, truth, spacing=(1., 1.)):
    power = (field**2).sum(axis=2)
    mask = np.ones(power.shape[-2:], dtype=bool)
    mask[4:-4, 4:-4] = False
    total = np.maximum(power.sum((-2, -1)), 1e-30)
    du_dy, du_dx = np.gradient(truth[:, :, 0], *spacing, axis=(-2, -1))
    dv_dy, dv_dx = np.gradient(truth[:, :, 1], *spacing, axis=(-2, -1))
    vorticity = np.abs(dv_dx - du_dy)
    shear = np.sqrt(du_dy**2 + du_dx**2 + dv_dy**2 + dv_dx**2)
    frequency = np.abs(np.fft.fft2(field, axes=(-2, -1), norm='ortho'))**2
    radius = np.hypot(np.fft.fftfreq(field.shape[-2])[:, None], np.fft.fftfreq(field.shape[-1]))
    area = {'grid_edge': power[..., mask].sum(-1) / total,
            'upstream_half': power[..., :field.shape[-1]//2].sum((-2, -1)) / total,
            'top10_energy_area': (np.sort(power.reshape(*power.shape[:2], -1), axis=-1)[..., -205:].sum(-1)
                                  / total)}
    for label, indicator in [('vorticity', vorticity), ('shear', shear)]:
        threshold = np.quantile(indicator, .9, axis=(-2, -1), keepdims=True)
        area[label + '_top10'] = (power * (indicator >= threshold)).sum((-2, -1)) / total
    for label, mask in [('low', radius < .0625), ('mid', (radius >= .0625) & (radius < .1875)),
                        ('high', radius >= .1875)]:
        area[label + '_frequency'] = frequency[..., mask].sum((-2, -1)) / total
    area['mse'] = (field**2).mean((-3, -2, -1))
    area['rms_fraction_change'] = np.pad(np.sqrt(area['mse'][:, 1:] / np.maximum(area['mse'][:, :-1], 1e-30)) - 1,
                                         ((0, 0), (0, 1)), constant_values=np.nan)
    flattened = field.reshape(*field.shape[:2], -1)
    norm = np.linalg.norm(flattened, axis=-1)
    area['adjacent_correlation'] = np.pad((flattened[:, 1:] * flattened[:, :-1]).sum(-1)
                                          / np.maximum(norm[:, 1:] * norm[:, :-1], 1e-30),
                                          ((0, 0), (0, 1)), constant_values=np.nan)
    return area


def table(cases, size, data, view, role):
    rows = pd.DataFrame(cases)[['file', 'start', 'group', 'aoa']].loc[np.repeat(np.arange(len(cases)), size)]
    return rows.assign(lead=np.tile(np.arange(1, size+1), len(cases)), form=view, role=role,
                       **{k: value.reshape(-1) for k, value in data.items()})


def analyze(residual, truth, cases, role, spacing=(1., 1.)):
    views, edges, modes = [], [], {}
    for label, matrix in matrices(residual).items():
        u, s, vt = np.linalg.svd(matrix, full_matrices=False)
        views.append(table(cases, matrix.shape[1], {
            **spectrum(s), **{f's{i+1}': s[..., i] for i in range(s.shape[-1])},
            **{f'ns{i+1}': s[..., i] / np.maximum(np.linalg.norm(s, axis=-1), 1e-30) for i in range(s.shape[-1])}
        }, label, role))
        overlap, next_stats = continuity(u[:, :-1], u[:, 1:])
        _, distant_stats = continuity(u[:, :-1], np.roll(u, -10, axis=1)[:, :-1])
        _, four_stats = continuity(u[:, :-4], u[:, 4:])
        eps = np.maximum(s[:, :, 0], 1e-30)
        gaps = {}
        for k in SUBSPACE_RANKS:
            gap = (s[:, :, k-1] - s[:, :, k]) / eps
            gaps[f'gap{k}'] = gap[:, :-1]
            gaps[f'gap{k}_after'] = gap[:, 1:]
            gaps[f'gap{k}_lag10'] = np.roll(gap, -10, axis=1)[:, :-1]
        edges.append(table(cases, matrix.shape[1]-1, {
            **next_stats,
            **{f'lag10_d{k}': distant_stats[f'd{k}'] for k in SUBSPACE_RANKS},
            **{f'lag4_d{k}': np.pad(four_stats[f'd{k}'], ((0, 0), (0, 3)), constant_values=np.nan)
               for k in SUBSPACE_RANKS},
            **gaps
        }, label, role))
        modes[label] = (u, s, vt, np.abs(overlap))
    return (pd.concat(views), pd.concat(edges),
            table(cases, residual.shape[1], localization(residual, truth, spacing), 'uv', role), modes)


def summarize(frame, groups, metrics):
    grouped = frame.groupby(groups, sort=True)[metrics]
    return pd.concat({label: grouped.agg(stat) for label, stat in
                      [('mean', 'mean'), ('q25', lambda v: v.quantile(.25)), ('median', 'median'),
                       ('q75', lambda v: v.quantile(.75))]}, axis=1).sort_index(axis=1)


def main():
    import h5py
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    published = Path('research/residual_20to20/results')
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    archive = args.cache / 'archive'
    scores = np.load(archive / 'mse.npz')
    groups = json.loads((published / 'provenance.json').read_text())
    groups['assessment'] = json.loads((published / 'assessment.json').read_text())['cases']
    collected = [[], [], []]
    for role in ('fit', 'selection', 'assessment'):
        residual = torch.load(archive / f'{role}_residual.pt', map_location='cpu').numpy().transpose(0, 2, 1, 3, 4)
        truth, spacings = [], []
        for case in groups[role]:
            start = case['start'] + 20
            with h5py.File(args.data / case['file'], 'r') as handle:
                truth.append(np.stack([handle[v][start:start+20, ::2, ::2] for v in ('u', 'v')], axis=1))
                dy = np.median(np.diff(handle['y'][::2, ::2], axis=0))
                dx = np.median(np.diff(handle['x'][::2, ::2], axis=1))
                spacings.append((dy, dx))
        if not np.allclose(spacings, spacings[0]):
            raise ValueError(f'Grid spacing varies across {role}')
        truth = np.array(truth)
        spectra, edges, local, modes = analyze(residual, truth, groups[role], role, spacings[0])
        if role == 'assessment':
            simple = np.stack([scores[f'{s}/C0'] for s in (7, 42, 109)]).mean(0)
            native = scores['Native']
            for i, label in enumerate(('u', 'v', 'uv')):
                axes = simple[..., i] if i < 2 else simple.mean(-1)
                base = native[..., i] if i < 2 else native.mean(-1)
                selected = spectra['form'] == label
                spectra.loc[selected, 'native_mse'] = base.ravel()
                spectra.loc[selected, 'simple_mse'] = axes.ravel()
            np.savez(args.cache / 'assessment-modes.npz', residual=residual,
                     **{f'{label}_{key}': value for label, parts in modes.items()
                        for key, value in zip(('u', 's', 'vt', 'overlap'), parts)})
        for items, frame in zip(collected, (spectra, edges, local)):
            items.append(frame)
    for name, parts in zip(('spectra', 'continuity', 'localization'), collected):
        pd.concat(parts).to_csv(output / f'{name}.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    for name, frame, metrics in [
        ('energy', pd.concat(collected[0]), ['e1','e3','e5','e10','e20','rank90','rank95','rank99','effective_rank']),
        ('distance', pd.concat(collected[1]), ['d1','d3','d5','d10','lag10_d1','lag10_d3','lag10_d5','lag10_d10',
                                              'diag5','match5','assignment5','reorder5','maxangle5']),
        ('regions', pd.concat(collected[2]), ['grid_edge','upstream_half','top10_energy_area','vorticity_top10',
                                             'shear_top10','low_frequency','mid_frequency','high_frequency',
                                             'mse','adjacent_correlation','rms_fraction_change'])]:
        for key in ('lead', 'group', 'aoa'):
            summarize(frame, ['role', 'form', key], metrics).to_csv(output / f'{name}_by_{key}.csv')


if __name__ == '__main__':
    main()
