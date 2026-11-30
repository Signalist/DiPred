"""Make the decision figure from the published development-set tables."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .common import HERE, OUT


def run():
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.3), constrained_layout=True)
    ax = axes[0, 0]
    relations = pd.read_csv(OUT / 'relations_summary.csv').query(
        "split=='development' and policy=='analogsplit' and k==4 and period=='21-200' and object=='remaining'")
    positions = np.arange(4)
    for axis, label, color in [('patch_coordinates','Patch coordinates','#206475'),
                               ('patch_locations','Spatial locations','#bc7138')]:
        row = relations.set_index('axis').loc[axis]
        ax.plot(positions, row[['adj','lag10','other_window','same_re_other_file']].astype(float),
                marker='o', label=label, color=color)
    ax.set(xticks=positions, xticklabels=['Lag 1','Lag 10','Other window','Other track¹'],
           ylabel='Rank-4 subspace overlap', ylim=(0, 1.04), title='A   Residual structure after background correction')
    ax.legend(frameon=False)
    ax = axes[0, 1]
    primary = pd.read_csv(OUT / 'offline_projection_paired.csv')
    secondary = pd.read_csv(OUT / 'offline_location_paired.csv')
    for offset, source, label, color in [(-.09,primary,'Coordinates','#206475'),(.09,secondary,'Locations²','#bc7138')]:
        rows = source.query("span=='mean200' and trajectory=='A' and object=='remaining' and metric=='mse' and base=='unprojected'").set_index('method').loc[['oracle','estimated']]
        ax.errorbar(np.arange(2)+offset, rows.effect,
                    yerr=[rows.effect-rows.low, rows.high-rows.effect], marker='o', ls='none',
                    capsize=4, label=label, color=color)
    ax.axhline(0, color='#555555', lw=.8)
    ax.set(xticks=[0,1], xticklabels=['True subspace','Causal estimate'],
           ylabel='MSE reduction (%)', title='B   Projecting the unconstrained increment')
    ax.legend(frameon=False)
    ax = axes[1, 0]
    contrasts = pd.read_csv(OUT / 'closed_loop_paired.csv')
    rows = contrasts.query("scope=='paired_seed_average' and method=='C' and span=='mean200' and metric=='mse'").set_index('base').loc[['A','B','D','E','analogsplit','analogdiagonal']]
    ax.axvline(0, color='#555555', lw=.8)
    ax.errorbar(rows.effect, np.arange(len(rows)), xerr=[rows.effect-rows.low,rows.high-rows.effect],
                fmt='o', capsize=3, color='#206475')
    ax.set(yticks=np.arange(len(rows)), yticklabels=['Supervised A','Smoothing B','Shuffled D','Fixed E','Analog split','Analog diagonal'],
           xlabel='MSE reduction of C vs. comparator (%)', title='C   Paired closed-loop comparisons, frames 1–200')
    ax.invert_yaxis()
    ax = axes[1, 1]
    for name, label, color, style in [('native','Backbone','#878787','-'),('analogsplit','Analog split','#222222','-'),
                                      ('C','Adjacent C','#bc7138','--'),('A','Supervised A','#206475',':')]:
        frames = pd.concat([pd.read_csv(path, usecols=['lead','mse']) for path in OUT.glob(f'frames_{name}_*.csv')
                            if path.stem.split('_')[2].isdigit()])
        ax.plot(frames.groupby('lead').mse.mean()*1e4, color=color, ls=style, lw=1.3, label=label)
    ax.set(xlabel='Forecast lead (frames)', ylabel='Frame MSE × 10⁴', title='D   Autonomous rollout over 400 frames')
    ax.legend(frameon=False, ncol=2, fontsize=8)
    for ax in axes.flat:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y', alpha=.16)
    fig.supxlabel('¹ Same Reynolds number and lead.   ² Four sampled windows within the first 200 frames.   Intervals resample 12 tracks.', fontsize=9)
    fig.savefig(HERE / 'decision.png', dpi=165)
    plt.close(fig)


if __name__ == '__main__':
    run()
