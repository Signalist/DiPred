"""Plot exact lead averages and within-window/long-lag subspace diagnostics."""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .report import read_csv


def curves(source, out):
    arrays = defaultdict(list)
    for row in read_csv(source / 'lead_curves.csv'):
        if row['metric'] != 'mse':
            continue
        arrays[row['arm'], row['seed']].append(float(row['joint']))
    raw = defaultdict(list)
    for (arm, _seed), y in arrays.items():
        raw[arm].append(y)
    if 'C0' not in raw:
        return
    values = {name: np.mean(y, axis=0) for name, y in raw.items()}
    controls = {'CS_shuffle', 'CM_shuffle', 'RS_shuffle', 'RM_shuffle', 'R0_no_prev', 'RS_no_prev', 'RM_no_prev', 'CA'}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, layout='constrained')
    base = values['C0']
    colors = {'C0': '#222222', 'Native': '#888888'}
    named = [name for name in values if name not in colors]
    colors.update(zip(named, plt.get_cmap('tab20').colors))
    for col, names in enumerate((set(values) - controls, controls | {'C0'})):
        for arm, y in values.items():
            if arm not in names:
                continue
            x = np.arange(1, len(y)+1)
            design = {'label': arm, 'color': colors[arm], 'linewidth': 1.5 if arm == 'C0' else 1.2, 'alpha': .9}
            axes[0, col].plot(x, 10000 * y, **design)
            axes[1, col].plot(x, 100 * (1 - y / base), **design)
        axes[0, col].legend(loc='upper left', fontsize=8, ncols=2)
        axes[0, col].set_title(('Core methods', 'Retrained controls')[col])
        axes[1, col].set_xlabel('Autonomous forecast lead (frames)')
        axes[1, col].axhline(0, color='#777777', linewidth=.8)
    axes[0, 0].set_ylabel('Physical MSE × 10⁴')
    axes[1, 0].set_ylabel('Improvement over C0 (%)')
    for ax in axes.ravel():
        for t in (20, 200, 400):
            ax.axvline(t, color='#BBBBBB', linewidth=.7)
        ax.grid(alpha=.15)
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(out / 'lead_curves.png', dpi=180)
    plt.close(fig)


def geometry(source, out):
    path = source / 'residual_geometry_summary.csv'
    if not path.exists():
        return
    rows = [r for r in read_csv(path) if r['patch'] == '4' and r['rank'] == '4']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True, layout='constrained')
    styles = {'Native': ('#284d7a', 'o'), 'C0': ('#a14331', 's')}
    labels = ('1 frame', '2 frames', '5 frames', '10 frames', '19 frames',
              '40 frames', '100 frames', 'Shuffled')
    lag = [f'within_window_lag_{n}' for n in (1, 2, 5, 10, 19)] + [
        'lag_40', 'lag_100', 'shuffled_same_condition_other_origin',
    ]
    for ax, kind in zip(axes, ('subspace', 'mode')):
        for arm, (color, marker) in styles.items():
            for centered in ('False', 'True'):
                y = {r['pairing']: float(r['similarity']) for r in rows if
                     (r['arm'], r['centered'], r['kind']) == (arm, centered, kind)}
                if not y:
                    continue
                tag = 'window-demeaned' if centered == 'True' else 'raw'
                face = 'white' if centered == 'True' else color
                ax.plot(range(len(lag) - 1), [y.get(label, np.nan) for label in lag[:-1]], label=f'{arm}, {tag}',
                        color=color, marker=marker, markerfacecolor=face,
                        linestyle='--' if centered == 'True' else '-')
                ax.plot(len(lag) - 1, y.get(lag[-1], np.nan), color=color, marker=marker, markerfacecolor=face)
        ax.axvline(len(lag) - 1.5, color='#CCCCCC', linewidth=.7)
        ax.set_title({'subspace': 'Top-4 subspace', 'mode': 'One-to-one mode similarity'}[kind])
        ax.grid(alpha=.18)
        ax.set_xticks(range(len(lag)), labels, rotation=45, ha='right')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Mean similarity among identifiable pairs')
    axes[0].legend(fontsize=8)
    fig.savefig(out / 'residual_geometry.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    curves(args.report, args.out)
    geometry(args.report, args.out)


if __name__ == '__main__':
    main()
