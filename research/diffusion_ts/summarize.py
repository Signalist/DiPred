"""Build two full-horizon figures and trajectory-weighted tables from raw CSVs."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .assessment import write_csv

METRICS = ('mse', 'increment_mse', 'high_frequency_error', 'predicted_high_frequency_energy',
           'target_high_frequency_energy', 'predicted_increment_energy', 'target_increment_energy')


def records(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def values_by_trajectory(rows):
    windows = defaultdict(list)
    for row in rows:
        key = row['method'], row['estimator'], row['seed'], row['file'], int(row['lead'])
        windows[key].append([float(row[k]) for k in METRICS])
    by_method = defaultdict(dict)
    across_seeds = defaultdict(list)
    for (method, mode, seed, file, lead), values in windows.items():
        mean = np.mean(values, axis=0)
        if seed:
            by_method[method, mode, seed][file, lead] = mean
        across_seeds[method, mode, file, lead].append(mean)
    for (method, mode, file, lead), values in across_seeds.items():
        by_method[method, mode, 'pooled'][file, lead] = np.mean(values, axis=0)
    return by_method


def relative(current, reference):
    return 100 * (1 - current / reference)


def score(out, destination):
    data = values_by_trajectory(records(out / 'assessment_windows.csv'))
    base = data['Backbone', 'point', 'pooled']
    base_curve = np.mean(np.stack([base[key] for key in sorted(base)]).reshape(-1, 20, len(METRICS)), axis=0)
    rows, overall, curves = [], [], {}
    for (method, estimator, seed), values in sorted(data.items()):
        keys = sorted(values)
        if keys != sorted(base) or not all((file, lead) in values for file, _ in keys for lead in range(1, 21)):
            raise ValueError(f'Missing paired full-horizon scores: {method}/{estimator}/{seed}')
        simple_key = ('SimpleRes', 'point', seed)
        simple = data.get(simple_key, data['SimpleRes', 'point', 'pooled'])
        simple_values = np.stack([simple[key] for key in keys]).reshape(-1, 20, len(METRICS))
        array = np.stack([values[key] for key in keys]).reshape(-1, 20, len(METRICS))
        curve = array.mean(axis=0)
        simple_curve = simple_values.mean(axis=0)
        contrasts = {'reduction_vs_backbone_pct': relative(curve[:, 0], base_curve[:, 0]),
                     'reduction_vs_simpleres_pct': relative(curve[:, 0], simple_curve[:, 0])}
        for i in range(20):
            rows.append({'method': method, 'estimator': estimator, 'seed': seed, 'lead': i + 1,
                         **dict(zip(METRICS, curve[i])),
                         **{key: value[i] for key, value in contrasts.items()}})
        all_leads = dict(zip(METRICS, curve.mean(axis=0)))
        overall.append({'method': method, 'estimator': estimator, 'seed': seed,
                        'trajectories': len(array),
                        'mse_all': all_leads['mse'], 'mse_last': curve[-1, 0],
                        'reduction_vs_backbone_pct': relative(all_leads['mse'], base_curve[:, 0].mean()),
                        'reduction_vs_simpleres_pct': relative(all_leads['mse'], simple_curve[:, 0].mean()),
                        'last_reduction_vs_backbone_pct': contrasts['reduction_vs_backbone_pct'][-1],
                        'last_reduction_vs_simpleres_pct': contrasts['reduction_vs_simpleres_pct'][-1],
                        'increment_mse': all_leads['increment_mse'],
                        'high_frequency_error': all_leads['high_frequency_error'],
                        'high_frequency_energy_ratio': all_leads['predicted_high_frequency_energy'] /
                        all_leads['target_high_frequency_energy'],
                        'increment_energy_ratio': all_leads['predicted_increment_energy'] /
                        all_leads['target_increment_energy']})
        if seed == 'pooled':
            curves[method, estimator] = curve[:, 0], contrasts['reduction_vs_backbone_pct']
    write_csv(destination / 'lead_mse.csv', rows)
    write_csv(destination / 'scores.csv', overall)
    plot(curves, destination)


def plot(curves, destination):
    variants = sorted({method.split('/')[0] for method, _ in curves if '/' in method})
    labels = {'joint': 'Joint denoiser', 'masked_history': 'Joint denoiser with masked history'}
    colors = {'off': '#2468a2', 'on': '#cd4c28'}
    for index, name, y_label in ((0, 'lead_mse', 'Physical MSE'),
                                 (1, 'lead_correction_rate', 'MSE reduction vs. backbone (%)')):
        fig, axes = plt.subplots(len(variants), 1, figsize=(8.4, 3.45 * len(variants)), sharex=True, squeeze=False)
        leads = np.arange(1, 21)
        for variant, ax in zip(variants, axes.flat):
            ax.plot(leads, curves['Backbone', 'point'][index], color='#111111', lw=1.3, label='Frozen backbone')
            ax.plot(leads, curves['SimpleRes', 'point'][index], color='#64646a', ls=':', lw=2., label='SimpleRes')
            for mode in ('off', 'on'):
                for estimator, style in (('mean4', '-'), ('single', '--')):
                    series = curves[f'{variant}/{mode}', estimator][index]
                    label = '4-draw mean' if estimator == 'mean4' else 'one draw'
                    ax.plot(leads, series, color=colors[mode], ls=style, lw=1.45, marker='.' if style == '-' else None,
                            label=f'Guidance {mode}, {label}', alpha=0.9 if style == '-' else 0.68)
            ax.set(title=labels[variant], ylabel=y_label, xticks=leads)
            if index == 0:
                ax.ticklabel_format(axis='y', style='sci', scilimits=(-4, -4))
            ax.grid(axis='y', alpha=0.25)
            ax.legend(fontsize=8, ncol=2, loc='best')
        axes[-1, 0].set_xlabel('Forecast frame')
        fig.tight_layout()
        fig.savefig(destination / f'{name}.png', dpi=170)
        plt.close(fig)


def guidance(out, destination):
    metrics = ('forecast_mse_on', 'forecast_mse_off', 'history_mse_on', 'history_mse_off',
               'output_change_rms', 'residual_rms_off')
    groups = defaultdict(list)
    for row in records(out / 'guidance_pairs.csv'):
        for seed in (row['seed'], 'pooled'):
            groups[row['variant'], seed, row['estimator'], row['file']].append(
                [float(row[m]) for m in metrics])
    methods = defaultdict(list)
    for (variant, seed, estimator, file), points in sorted(groups.items()):
        methods[variant, seed, estimator].append(np.mean(points, axis=0))
    rows = []
    for (variant, seed, estimator), values in sorted(methods.items()):
        array = np.stack(values)
        avg = array.mean(axis=0)
        draw = np.random.default_rng(431).integers(len(array), size=(5000, len(array)))
        means = array[draw].mean(axis=1)
        interval = np.percentile(relative(means[:, 0], means[:, 1]), [2.5, 97.5])
        rows.append({'variant': variant, 'seed': seed, 'estimator': estimator,
                     'forecast_gain_pct': relative(avg[0], avg[1]),
                     'forecast_gain_bootstrap_lo': interval[0], 'forecast_gain_bootstrap_hi': interval[1],
                     'trajectories_improved': int((array[:, 0] < array[:, 1]).sum()),
                     'trajectories': len(array), 'history_gain_pct': relative(avg[2], avg[3]),
                     **dict(zip(metrics, avg))})
    write_csv(destination / 'guidance_effect.csv', rows)


def validation(out, destination):
    trials, gradients = [], []
    for path in sorted(out.glob('*-lock.json')):
        lock = json.loads(path.read_text())
        for row in lock['trials']:
            trials.append({'variant': lock['variant'], 'seed': lock['seed'], **row,
                           'native_mse': lock['native_mse'], 'simple_res_mse': lock['simple_mse'],
                           'selected': row == lock['selected'], 'paired_positive': row == lock['nonzero']})
    for path in sorted(out.glob('*-gradient.json')):
        variant, seed, _ = path.stem.split('-')
        gradients.extend({'variant': variant, 'seed': seed, **row} for row in json.loads(path.read_text()))
    write_csv(destination / 'validation_grid.csv', trials)
    write_csv(destination / 'validation_gradient.csv', gradients)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    score(args.run, args.destination)
    guidance(args.run, args.destination)
    validation(args.run, args.destination)
