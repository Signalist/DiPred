"""Aggregate paired model scores by original trajectory, keeping all leads."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.residual_20to20.data import CFG, digest
from research.structured_residual.core import SOURCE_PROTOCOL

SEEDS = CFG['seeds']


def paired(ref, model):
    draw = np.random.default_rng(23089).integers(len(ref), size=(5000, len(ref)))
    effect = 100 * (1 - model.mean(0) / ref.mean(0))
    values = 100 * (1 - model[draw].mean(1) / ref[draw].mean(1))
    lo, hi = np.quantile(values, [.025, .975], axis=0)
    return effect, lo, hi


def score_files(cache, model_dir, out, score_dir=None):
    columns = {}
    metadata = []
    score_dir = score_dir or (model_dir / 'scores')
    records = json.loads(SOURCE_PROTOCOL.read_text())['records']['test']
    for record in records:
        file = record['file']
        name = Path(file).with_suffix('.npz')
        old = cache / 'historical-test' / name
        new = score_dir / name
        origins = np.arange(record['frames'] - 39)
        with np.load(old) as published, np.load(new) as ablation:
            if any(not np.array_equal(origins, archive['starts']) for archive in (published, ablation)):
                raise ValueError(f'Missing or displaced full test origins: {file}')
            current = {k: published[k] for k in published.files if k not in ('metadata', 'base', 'starts')}
            current.update({k: ablation[k] for k in ablation.files if k != 'starts'})
            for method, score in current.items():
                if score.shape != (len(origins), 20, 2) or not np.isfinite(score).all():
                    raise ValueError(f'Invalid test scores: {file}/{method}')
                columns.setdefault(method, []).append(score.mean(0, dtype=np.float64))
            metadata.append({**record, 'origins': len(origins),
                             'source': json.loads(str(published['metadata'])),
                             'baseline_npz_sha256': digest(old), 'ablation_npz_sha256': digest(new)})
    arrays = {key: np.stack(value) for key, value in columns.items()}
    for method in ('C0', 'CS', 'CM'):
        arrays[method] = np.stack([arrays[f'{i}/{method}'] for i in SEEDS]).mean(0)
    arms = [k.split('-', 1)[1] for k in arrays if k.startswith(f'{SEEDS[0]}-')]
    for arm in arms:
        arrays[arm] = np.stack([arrays[f'{i}-{arm}'] for i in SEEDS]).mean(0)
    for term in ('energy', 'alignment'):
        arrays[f'C0_{term}'] = np.stack([arrays[f'{i}/C0/{term}'] for i in SEEDS]).mean(0)

    rows, comparisons, seed_results = [], [], []
    refs = {'C0': 'Native', 'CS': 'C0', 'CM': 'C0', 'B': 'Native',
            **{arm: 'B' for arm in arms if arm != 'B'}}
    for method, array in arrays.items():
        for record, sample in zip(records, array):
            for lead, pair in enumerate(sample, 1):
                for ch, mse in zip(('u', 'v'), pair):
                    rows.append({'method': method, 'file': record['file'], 'group': record['group'],
                                 'aoa': record['aoa'], 'lead': lead, 'channel': ch, 'value': mse})
        if method not in refs:
            continue
        ref = arrays[refs[method]]
        for (left, right) in [(1, 20)] + [(i, i) for i in range(1, 21)]:
            section = slice(left-1, right)
            a, b = [x[:, section].mean((1, 2)) for x in (ref, array)]
            effect, lo, hi = paired(a, b)
            comparisons.append({'method': method, 'reference': refs[method], 'lead_start': left,
                                'lead_end': right, 'mse': b.mean(), 'reference_mse': a.mean(),
                                'gain_pct': effect, 'lower95': lo, 'upper95': hi,
                                'better_tracks': int((b < a).sum()), 'tracks': len(a)})
    for seed in SEEDS:
        for method in ('C0', 'CS', 'CM', *arms):
            if method in ('C0', 'CS', 'CM'):
                observed = arrays[f'{seed}/{method}']
                reference = arrays['Native'] if method == 'C0' else arrays[f'{seed}/C0']
            else:
                observed = arrays[f'{seed}-{method}']
                reference = arrays['Native'] if method == 'B' else arrays[f'{seed}-B']
            effect, lo, hi = paired(reference.mean((1, 2)), observed.mean((1, 2)))
            seed_results.append(dict(method=method, seed=seed, mse=observed.mean(), reference_mse=reference.mean(),
                                     gain_pct=effect, lower95=lo, upper95=hi))
    pd.DataFrame(seed_results).to_csv(out / 'test_by_seed.csv', index=False)
    pd.DataFrame(rows).to_csv(out / 'test_by_trajectory_and_lead.csv.gz', index=False,
                             compression={'method': 'gzip', 'mtime': 0})
    pd.DataFrame(comparisons).to_csv(out / 'test_paired.csv', index=False)
    (out / 'full_test_coverage.json').write_text(json.dumps(metadata, indent=2) + '\n')


def predictability(out):
    frame = pd.read_csv(out / 'spectra.csv.gz').query("role == 'assessment' and form == 'uv'")
    edges = pd.read_csv(out / 'continuity.csv.gz').query("role == 'assessment' and form == 'uv'")
    merged = frame.merge(edges[['file', 'start', 'lead', 'd5']], on=['file', 'start', 'lead'], how='left')
    report, differences = [], []
    for feature, sign in [('e5', 1), ('d5', -1)]:
        chosen = merged.dropna(subset=[feature]).copy()
        chosen['high_structure'] = sign * (chosen[feature] - chosen.groupby('lead')[feature].transform('median')) > 0
        group = (chosen.groupby(['file', 'lead', 'high_structure'])[['native_mse', 'simple_mse']]
                 .mean().reset_index())
        matched = group.pivot(index=['file', 'lead'], columns='high_structure', values=['native_mse', 'simple_mse'])
        # Main summary weights each represented file equally. Within-file matching is
        # reported separately because sparse origins may never straddle a threshold.
        for endpoint in (-1, *sorted(group['lead'].unique())):
            selected = group if endpoint < 0 else group[group.lead == endpoint]
            cells = selected.groupby(['file', 'high_structure'])[['native_mse', 'simple_mse']].mean()
            matched_cells = matched if endpoint < 0 else matched[matched.index.get_level_values('lead') == endpoint]
            both = matched_cells.dropna()
            if len(both):
                arrays = both.groupby('file').mean()
                costs = np.stack([arrays[name].to_numpy() for name in ('native_mse', 'simple_mse')], axis=-1)
                rng = np.random.default_rng(23089)
                draw = rng.integers(len(costs), size=(5000, len(costs)))
                avg = costs[draw].mean(1)
                effect = 100*(1 - avg[:, :, 1]/avg[:, :, 0])
                point = 100*(1 - costs[:, :, 1].mean(0)/costs[:, :, 0].mean(0))
                lo, hi = np.quantile(effect[:, 1]-effect[:, 0], [.025,.975])
                differences.append(dict(feature=feature, lead=endpoint, files=len(costs), cells=len(both),
                                        gain_difference_pp=point[1]-point[0], lower95=lo, upper95=hi))
            for high in (False, True):
                part = cells.xs(high, level='high_structure')
                a, b = part.native_mse.to_numpy(), part.simple_mse.to_numpy()
                effect, lo, hi = paired(a, b)
                report.append({'feature': feature, 'lead': endpoint, 'high_structure': high,
                               'origins': int(((chosen['high_structure'] == high)
                                              & ((endpoint < 0) | (chosen.lead == endpoint))).sum()),
                               'files': len(part), 'matched_file_lead_cells': len(both),
                               'native_mse': a.mean(), 'simple_mse': b.mean(),
                               'gain_pct': effect, 'lower95': lo, 'upper95': hi})
    pd.DataFrame(report).to_csv(out / 'predictability_groups.csv', index=False)
    pd.DataFrame(differences).to_csv(out / 'predictability_matched.csv', index=False)


def continuity_controls(out):
    own = pd.read_csv(out / 'continuity.csv.gz').query("role == 'assessment' and form == 'uv'")
    transfer = pd.read_csv(out / 'transfer_continuity.csv.gz').query("role == 'controlled_cylinder' and form == 'uv'")
    rows = []
    for k in (1, 3, 5, 10):
        d = f'd{k}'
        gaps = [f'gap{k}', f'gap{k}_after', f'gap{k}_lag10']
        subset = own[(own[gaps] >= .01).all(axis=1)]
        difference = (subset[f'lag10_{d}']-subset[d]).groupby(subset['file']).mean().to_numpy()
        draw = np.random.default_rng(23089).integers(len(difference), size=(5000, len(difference)))
        lo, hi = np.quantile(difference[draw].mean(1), [.025,.975])
        rows.append(dict(rank=k, valid_edges=len(subset), all_edges=len(own), tracks=len(difference),
                         distance_advantage=difference.mean(), lower95=lo, upper95=hi,
                         foil_median_20ms=own.loc[own.lead <= 16, d].median(),
                         cylinder_median_20ms=transfer[f'lag4_{d}'].median()))
    pd.DataFrame(rows).to_csv(out / 'continuity_controls.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--models', type=Path)
    parser.add_argument('--scores', type=Path)
    args = parser.parse_args()
    predictability(args.out)
    continuity_controls(args.out)
    if args.models:
        score_files(args.cache, args.models, args.out, args.scores)


if __name__ == '__main__':
    main()
