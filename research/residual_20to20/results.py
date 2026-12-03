"""Summarize per-trajectory 20-to-20 accuracy and archive the exact run outputs."""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from ..structured_residual.analysis.release import archive
from ..structured_residual.evaluate import csv_write
from ..structured_residual.run import save_json
from .data import CFG, digest
from .forecast import ARMS

REFERENCES = {
    'CLS': ('CS', 'CLS_random', 'CLS_shuffle'), 'CLM': ('CM',),
    'ZSVD': ('Z0', 'ZSVD_shuffle', 'PSVD', 'RS', 'RM'),
    'Z0': ('P0', 'R0'), 'PSVD': ('P0',),
}


def summarize(run, out):
    cases = json.loads((run / 'assessment.json').read_text())['cases']
    files = sorted({r['file'] for r in cases})
    groups = [np.array([i for i, r in enumerate(cases) if r['file'] == file]) for file in files]
    if len(files) != 12 or any(len(g) != 2 for g in groups):
        raise ValueError('Unexpected assessment cohort')
    seeds = CFG['seeds']
    lock_path = run / 'freeze.json'
    lock = json.loads(lock_path.read_text())
    if digest(lock_path) != json.loads((run / 'assessment.json').read_text())['freeze_sha256']:
        raise ValueError('Assessment has the wrong weight freeze')
    packed = {}
    contrasts, leads, trajectory, geometry, geometry_pairs = [], [], [], [], []
    with np.load(run / 'mse.npz') as p:
        if set(p.files) != {'Native', *(f'{s}/{a}' for s in seeds for a in ARMS)}:
            raise ValueError('Incomplete comparison')
        for arm in ('Native', *ARMS):
            arrays = [p['Native']] if arm == 'Native' else [p[f'{s}/{arm}'] for s in seeds]
            if any(a.shape != (len(cases), 20, 2) or not np.isfinite(a).all() for a in arrays):
                raise ValueError(f'Invalid score array: {arm}')
            packed[arm] = np.array([[a[g].mean(0, dtype=np.float64) for g in groups] for a in arrays])
    draws = np.random.default_rng(3392).integers(len(files), size=(CFG['bootstrap_samples'], len(files)))
    for arm, values in packed.items():
        combined = values.mean(0)
        for i, s in enumerate(('Native',) if arm == 'Native' else seeds):
            for file, trace in zip(files, values[i]):
                u, v = trace.mean(0)
                trajectory.append({'arm': arm, 'seed': s, 'file': file, 'mse': (u + v) / 2, 'u': u, 'v': v})
        for lead, (u, v) in enumerate(combined.mean(0), 1):
            leads.append({'arm': arm, 'lead': lead, 'mse': (u + v) / 2, 'u': u, 'v': v,
                          'improvement_vs_C0_pct': 100 * (1 - (u + v) / packed['C0'][:, :, lead-1].mean() / 2)})
        for ref in ('Native', 'C0', *REFERENCES.get(arm, ())):
            if arm == ref:
                continue
            a = values.mean((2, 3))
            b = packed[ref].mean((2, 3))
            series = [('seed_mean', a.mean(0), b.mean(0))]
            for i, s in enumerate(seeds):
                series.append((s, a[i if len(a) > 1 else 0], b[i if len(b) > 1 else 0]))
            for seed, method, baseline in series:
                lo, hi = np.percentile(100 * (1 - method[draws].mean(1) / baseline[draws].mean(1)), (2.5, 97.5))
                contrasts.append({'arm': arm, 'reference': ref, 'seed': seed, 'mse': method.mean(),
                                  'reference_mse': baseline.mean(), 'improvement_pct': 100 * (1 - method.mean() / baseline.mean()),
                                  'low95': lo, 'high95': hi, 'improved_trajectories': int((method < baseline).sum()),
                                  'trajectories': len(files)})
    with np.load(run / 'representation.npz') as p:
        for arm in ('raw', 'reconstruction', 'random'):
            for metric in ('rank4_mse', 'full_mse', 'energy', 'subspace_adjacent', 'subspace_shuffled',
                           'mode_adjacent', 'mode_shuffled'):
                values = np.stack([p[f'{s}_{arm}_{metric}'] for s in seeds])
                valid = np.isfinite(values)
                if not valid.any():
                    continue
                geometry.append({'arm': arm, 'metric': metric, 'mean': np.nanmean(values),
                                 'coverage': valid.mean()})
        for arm in ('reconstruction', 'random'):
            for metric in ('subspace', 'mode'):
                scores = []
                for variant in ('raw', arm):
                    adjacent = np.stack([p[f'{s}_{variant}_{metric}_adjacent'] for s in seeds])
                    shuffled = np.stack([p[f'{s}_{variant}_{metric}_shuffled'] for s in seeds])
                    scores.append(adjacent - shuffled)
                valid = np.isfinite(scores[0]) & np.isfinite(scores[1])
                a, b = [np.array([v[:, g][valid[:, g]].mean(dtype=np.float64) for g in groups])
                        for v in scores]
                delta = b - a
                lo, hi = np.percentile(delta[draws].mean(1), (2.5, 97.5))
                geometry_pairs.append({'arm': arm, 'metric': metric, 'raw_advantage': a.mean(),
                                       'latent_advantage': b.mean(), 'difference': delta.mean(),
                                       'low95': lo, 'high95': hi, 'common_coverage': valid.mean()})
    cost = json.loads((run / 'compute.json').read_text())
    costs = [{'seed': k.split('/')[0], 'arm': k.split('/')[1], **v} for k, v in cost.items()]
    fig, ax = plt.subplots(figsize=(8, 4.2), layout='constrained')
    for name in ('Native', 'R0', 'CS', 'CLS', 'Z0', 'ZSVD', 'PSVD'):
        subset = [r for r in leads if r['arm'] == name]
        ax.plot([r['lead'] for r in subset], [r['improvement_vs_C0_pct'] for r in subset], label=name)
    ax.axhline(0, color='gray', lw=.7)
    ax.set(xlabel='Predicted frame', ylabel='Physical MSE reduction vs. C0 (%)', xticks=[1, 5, 10, 15, 20])
    ax.grid(alpha=.2)
    ax.legend(ncol=4, frameon=False)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / 'lead_mse.png', dpi=180)
    plt.close(fig)
    for name, data in [('paired', contrasts), ('lead', leads), ('trajectory', trajectory),
                       ('representation', geometry), ('representation_paired', geometry_pairs),
                       ('costs', costs)]:
        p = out / f'{name}.csv'
        csv_write(p, data)
        p.write_bytes(p.read_bytes().replace(b'\r\n', b'\n'))
    for key, h in lock['weights'].items():
        if digest(run / 'trained' / key / 'model.pt') != h:
            raise ValueError(f'Unexpected model: {key}')
    shards = {'models': [p for folder in ('trained', 'warmup', 'codec')
                         for p in (run / folder).rglob('*') if p.is_file()],
              'residuals': list(run.glob('*_residual.pt')),
              'raw_scores': [run / p for p in ('mse.npz', 'representation.npz', 'compute.json')]}
    manifest = {}
    for key, paths in shards.items():
        paths = {str(p.relative_to(run)): digest(p) for p in paths}
        if not paths:
            raise ValueError(f'Missing archive inputs: {key}')
        name = f'{key}.tar.gz'
        manifest[name] = {**archive(run, paths, out / name), 'members': paths}
    for name in ('provenance.json', 'freeze.json', 'assessment.json', 'fit.log'):
        source = run / name
        if source.is_file():
            shutil.copyfile(source, out / name)
    files = {p.name: digest(p) for p in out.iterdir() if p.is_file() and p.name != 'manifest.json'}
    save_json(out / 'manifest.json', {'observations': 20, 'predictions': 20, 'models': len(lock['weights']),
                                     'archives': manifest, 'files': files})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    summarize(a.run, a.out)
