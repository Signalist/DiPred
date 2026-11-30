"""Trajectory-paired statistics and figures using only already-scored releases."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
SPANS={'first20':(1,20),'mean200':(1,200),'end200':(161,200),'mean400':(1,400),'end400':(361,400)}
PLOT=OUT/'figures'
COLORS={'native':'#525e68','analogsplit':'#087e83','analogdiagonal':'#78aaa9','bridgeon':'#af682b','bridgeperm':'#946888','bridgeoff':'#a7a285'}
LABEL={'native':'DiPred','analogsplit':'Mean + contrast','analogdiagonal':'Framewise','bridgeon':'Ordered + boundary update','bridgeperm':'Permuted + boundary update','bridgeoff':'Ordered without update'}


def windows(split):
    parts=[]
    for p in sorted((OUT/split).glob('*_windows.csv')):
        tag=p.name.removesuffix('_windows.csv') if hasattr(str,'removesuffix') else p.name[:-12]
        meta=json.loads((p.parent/(tag+'.json')).read_text())
        a=pd.read_csv(p)
        for k in ('arm','stride','seed'):
            a[k]=meta[k]
        parts.append(a)
    return pd.concat(parts,ignore_index=True)


def paired(df,pairs,outcome,keys=()):
    rows=[]
    for (span,(lo,hi)) in SPANS.items():
        a=df[df['first'].between(lo,hi)].groupby(['arm','file',*keys])[outcome].mean().reset_index()
        for new,base in pairs:
            left=a[a.arm==new].set_index(['file',*keys])[outcome]
            right=a[a.arm==base].set_index(['file',*keys])[outcome]
            if left.empty or right.empty:
                continue
            assert left.index.equals(right.index)
            x,y=left.values,right.values
            gen=np.random.default_rng(413)
            ix=gen.integers(0,len(x),size=(5000,len(x)))
            gain=100*(1-x[ix].mean(1)/y[ix].mean(1))
            rows.append(dict(span=span,metric=outcome,arm=new,reference=base,gain=100*(1-x.mean()/y.mean()),
                       low=np.quantile(gain,.025),high=np.quantile(gain,.975),wins=int((x<y).sum()),n=len(x)))
    return rows


def summarize(split):
    a=windows(split)
    stats,tracks=[],[]
    for span,(lo,hi) in SPANS.items():
        z=a[a['first'].between(lo,hi)]
        groups=['arm','stride','seed','file','group']
        tr=z.groupby(groups,as_index=False).mean(numeric_only=True)
        tr['span']=span
        tracks.append(tr)
        for (arm,stride,seed),v in tr.groupby(['arm','stride','seed']):
            collapse=z[(z.arm==arm)&(z.stride==stride)&(z.seed==seed)]
            stats.append(dict(split=split,span=span,arm=arm,stride=stride,seed=seed,mse=v.mse.mean(),
               mean_error=v.mean_error.mean(),fluct_error=v.fluct_error.mean(),
               fluct_energy_ratio=v.fluct_pred.mean()/v.fluct_true.mean(),
               fluct_alignment=v.fluct_alignment.mean(),vorticity_energy_ratio=v.vorticity_energy_ratio.mean(),
               vorticity_mse_grid=v.vorticity_mse_grid.mean(),jump_mse=v.jump_error.mean(),
               nonfinite_blocks=int((collapse.finite<1).sum()),
               fraction_blocks_below_5pct_power=(collapse.fluct_pred<.05*collapse.fluct_true).mean(),
               worst_trajectory_mse=v.mse.max()))
    pd.DataFrame(stats).to_csv(OUT/(split+'_summary.csv'),index=False)
    pd.concat(tracks).to_csv(OUT/(split+'_trajectories.csv'),index=False)
    pairs=[('analogsplit',k) for k in ('native','analogdiagonal','analogmiddle','nnfree','oldG','equilibrium','frame','analogmean')]
    pairs += [('bridgeon',k) for k in ('native','bridgeoff','bridgeperm','analogsplit')]
    pairs += [('joint','frame'),('rrpred4','rrpca4'),('trordered','trshuffle'),('analogphase','analogreverse')]
    subset=a[(a.stride==20)&(a.seed==42)]
    pd.DataFrame(paired(subset,pairs,'mse')).to_csv(OUT/(split+'_contrasts.csv'),index=False)
    files=[OUT/(split+'_distribution.csv')]
    extra=OUT/(split+'_distribution_bridge.csv')
    if extra.exists(): files.append(extra)
    dist=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    drows=[]
    for span,(lo,hi) in SPANS.items():
        sel=dist[dist['first'].between(lo,hi)]
        summary=sel.groupby('arm').mean(numeric_only=True)
        summary['energy_ratio']=summary.pred_variance/summary.obs_variance
        summary['span']=span
        drows.append(summary)
    pd.concat(drows).to_csv(OUT/(split+'_distribution_summary.csv'))
    pairs2=[('bridgeon',k) for k in ('bridgeoff','bridgeperm','analogsplit','native')]
    scores=['single_mse','ensemble_mse','variogram1','variogram5','variogram10','jump_mse','energy_score','crps']
    pd.DataFrame([r for metric in scores for r in paired(dist,pairs2,metric)]).to_csv(OUT/(split+'_distribution_contrasts.csv'),index=False)
    return subset,dist


def draw(splits):
    PLOT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})
    fig,axes=plt.subplots(2,len(splits),figsize=(5*len(splits),6.5),squeeze=False,sharex=True)
    for j,(split,(a,d)) in enumerate(splits.items()):
        g=a.groupby(['arm','first']).mean(numeric_only=True).reset_index()
        u=d.groupby(['arm','first']).mean(numeric_only=True).reset_index()
        for k in ('native','analogsplit','bridgeon','bridgeperm'):
            v=g[g.arm==k] if k in ('native','analogsplit') else u[u.arm==k]
            mass='mse' if k in ('native','analogsplit') else 'single_mse'
            axes[0,j].plot(v['first']+9.5,v[mass]*1e4,color=COLORS[k],label=LABEL[k],lw=1.65)
            v=u[u.arm==k]
            axes[1,j].plot(v['first']+9.5,v.pred_variance/v.obs_variance,color=COLORS[k],lw=1.65)
        axes[0,j].set_title('Development' if split=='development' else 'Frozen historical test')
        axes[0,j].set_ylabel('Velocity MSE (×10⁻⁴)')
        axes[1,j].axhline(1,color='0.6',ls='--',lw=.8)
        axes[1,j].set_ylabel('Within-block variance / measured')
        axes[1,j].set_xlabel('Forecast lead (frames)')
        for ax in axes[:,j]: ax.grid(axis='y',alpha=.18)
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOT/'closed_loop.png',bbox_inches='tight')
    plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(9,3.4))
    a=pd.read_csv(OUT/'relation_development.csv')
    for band,label in [('full','Full field'),('box5','5×5 spatial average'),('detail','Remainder')]:
        s=a[a.band==band].groupby('t').mean(numeric_only=True)
        ax[0].plot(s.index+10,s.shared,label=label)
    ax[0].set(xlabel='Forecast lead (frames)',ylabel='Residual energy in block mean',ylim=(0,1))
    ax[0].legend(frameon=False,fontsize=8)
    f=pd.read_csv(OUT/'transport_probe.csv')
    for split,label in [('train','Train'),('development','Development')]:
        s=f[f.split==split].groupby('first').mean(numeric_only=True)
        ax[1].plot(s.index+9.5,s['corr'],label=label)
    ax[1].axhline(0,ls='--',color='.55',lw=.8)
    ax[1].set(xlabel='Forecast lead (frames)',ylabel='Transported vs measured fluctuation cosine')
    ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(PLOT/'residual_structure.png',bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    draw({s:summarize(s) for s in ['development','test'] if (OUT/(s+'_distribution.csv')).exists()})
