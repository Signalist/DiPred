"""Plot attainment and paired forecast errors for the primary evaluation panel."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import RESULT


def main():
    coverage = pd.read_csv(RESULT/'sweep-coverage.csv').query("role=='locked12'").sort_values('epsilon')
    pairs = pd.read_csv(RESULT/'sweep-paired.csv').query(
        "role=='locked12' and unit=='draw' and scope=='after_update'")
    xs = np.arange(len(coverage))
    labels = [f'{n:g}' for n in coverage.epsilon * 1e5]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.65), constrained_layout=True)
    left, right = axes
    bottom = np.zeros(len(xs))
    for col, label, color in [('entry','At entry','#adb7c3'), ('later','After an update','#236a85'),
                              ('not_reached','Unreached','#e1c4ac')]:
        frac = 100*coverage[col]/coverage.paths
        left.bar(xs,frac,bottom=bottom,color=color,width=.59,label=label)
        bottom += frac.to_numpy()
    left.set(title='History threshold attainment', ylabel='Percent of all draws', ylim=(0,102))
    for ctrl, label, color, offset in [('low','Low noise, no update','#236a85',-.08),
                                        ('fixed','Original sampler','#a04835',.08)]:
        row = pairs.loc[pairs.control.eq(ctrl)].sort_values('epsilon')
        # A positive change means that threshold stopping increased the prediction error.
        mid = -row.gain_pct.to_numpy()
        low = -row.hi.to_numpy()
        high = -row.lo.to_numpy()
        valid = np.isfinite(low) & np.isfinite(high)
        right.vlines((xs+offset)[valid],low[valid],high[valid],color=color,linewidth=1.5)
        right.plot(xs+offset,mid,linewidth=0,marker='o',color=color,label=label)
    right.axhline(0,linewidth=.8,color='#555555')
    right.set(title='Draws reaching after an update',ylabel='Paired future MSE change (%)')
    for ax in axes:
        ax.set_xlabel('History MSE threshold (× 10⁻⁵)')
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.2),ncol=1,fontsize=8,frameon=False)
    fig.savefig(RESULT/'locked12-thresholds.png',dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    main()
