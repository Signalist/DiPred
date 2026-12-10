"""Export reproducible plots of the measured fields and trajectory-level scores."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .records import read_stats

METHODS = {'M0': 'Native', 'M1': 'SimpleRes', 'M2': 'Calibrated SimpleRes',
           'M3': 'Optimized SimpleRes', 'M4': 'Matched CNN', 'M5': 'Selected candidate'}
COLORS = dict(zip(METHODS, ('#252525','#ba5038','#896db2','#236591','#717b20','#00856e')))
plt.rcParams.update({'font.size': 10, 'axes.spines.top':False, 'axes.spines.right':False,
                     'figure.dpi':130, 'pdf.fonttype':42})


def save(fig, output, name):
    for ext in ('pdf','png'):
        fig.savefig(output/f'{name}.{ext}', dpi=180)
    plt.close(fig)


def curves(stats, output):
    data = pd.read_csv(stats/'paired.csv').query('lead > 0 and reference == "M0"')
    attr = read_stats(stats,'attribution')
    lead = attr.query('dimension == "field"').groupby(['arm','lead'])[['mse','r2','two_A','Q']].mean()
    lead['rho'] = lead.two_A/(2*(lead.r2*lead.Q).pow(.5)).clip(lower=1e-30)
    seeds = attr.query('dimension == "field"').groupby(['arm','seed','lead']).mse.mean().unstack('lead')
    native = lead.loc['M0'].mse.to_numpy()
    rng = np.random.default_rng(23089)
    by_file = attr.query('dimension == "field" and arm == "M0"').groupby(['file','lead']).mse.mean().unstack()
    boot = rng.integers(len(by_file),size=(5000,len(by_file)))
    nlo,nhi = np.quantile(by_file.to_numpy()[boot].mean(1),(.025,.975),axis=0)
    for score, ylabel in [('mse','Physical MSE (m²/s²)'),('gain_pct','MSE reduction vs. Native (%)')]:
        fig, ax = plt.subplots(figsize=(10,4),constrained_layout=True)
        x = np.arange(1,21)
        scale = score == 'mse'
        ax.plot(x,native if scale else np.zeros_like(native),label=METHODS['M0'],color=COLORS['M0'])
        if scale:
            ax.fill_between(x,nlo,nhi,color=COLORS['M0'],alpha=.08)
        for arm in tuple(METHODS)[1:]:
            z = data[data.arm == arm].sort_values('lead')
            shade = ('mse_lo','mse_hi') if scale else ('lower95','upper95')
            ax.plot(x,z[score],label=METHODS[arm],color=COLORS[arm],lw=1.65)
            ax.fill_between(x,z[shade[0]].to_numpy(),z[shade[1]].to_numpy(),color=COLORS[arm],alpha=.08)
            for individual in seeds.loc[arm].to_numpy():
                ax.plot(x,individual if scale else 100*(1-individual/native),lw=.65,color=COLORS[arm],alpha=.35)
        ax.set(xlim=(1,20),xticks=x,xlabel='Lead',ylabel=ylabel)
        ax.legend(ncol=2,fontsize=8,loc='upper left' if scale else 'best',frameon=False)
        save(fig,output,'final_'+score)
    fig, axes = plt.subplots(2,2,figsize=(10,6),constrained_layout=True)
    a,b,c,d = axes.flat
    x = np.arange(1,21)
    a.plot(x,lead.loc['M0'].mse,label='Native')
    a.plot(x,lead.loc['M1'].mse,label='SimpleRes')
    a.set_ylabel('Physical MSE (m²/s²)')
    for ax, keys in [(b,('two_A','Q')),(c,('rho',))]:
        for k in keys:
            ax.plot(x,lead.loc['M1'][k],label={'two_A':'2A','Q':'Q','rho':'Cosine alignment'}[k])
        ax.set_xlabel('Lead')
    oracle = pd.read_csv(stats/'oracle.csv').groupby('partition',sort=False).mean(numeric_only=True)
    pos = np.arange(len(oracle))
    d.barh(pos-.17,100*oracle.bounded_gain/native.mean(),height=.33,label='0 ≤ α ≤ 1')
    d.barh(pos+.17,100*oracle.unconstrained_gain/native.mean(),height=.33,label='Unconstrained')
    d.set(yticks=pos,yticklabels=oracle.index,xlabel='Oracle MSE reduction (%)')
    for ax in axes.flat:
        ax.legend(frameon=False,fontsize=8)
    save(fig,output,'failure_mechanism')


def panel(ax,x,y,value,title,cmap,maximum,minimum=None):
    image = ax.pcolormesh(x,y,value,cmap=cmap,vmin=-maximum if minimum is None else minimum,
                          vmax=maximum,shading='auto',rasterized=True)
    ax.set(title=title,aspect='equal',xlabel='x (m)',ylabel='y (m)')
    return image


def fields(stats,output):
    with np.load(stats/'case.npz') as f:
        x,y=f['coordinates_x'],f['coordinates_y']
        b,t,c0,c5=(f[key] for key in ('b','x','M1','M5'))
        r=t-b
        for k,ch in enumerate('uv'):
            flow = max(np.abs(t[k]).max(),np.abs(b[k]+c5[k]).max(),np.abs(b[k]).max())
            err = max(np.abs(value[k]).max() for value in (r,c0,c5,r-c0,r-c5))
            gain = (r*r-(r-c5)**2).mean(0)
            fig, axes=plt.subplots(3,4,figsize=(13,8),constrained_layout=True)
            values=[(t[k],'Observed target',flow),(b[k],'Native forecast',flow),
                    ((b+c5)[k],'Corrected field',flow),(r[k],'True residual',err),
                    (c0[k],'SimpleRes correction',err),(c5[k],'Candidate correction',err),
                    (r[k],'Native error',err),((r-c0)[k],'SimpleRes error',err),
                    ((r-c5)[k],'Candidate error',err),(gain,'Local MSE gain',np.abs(gain).max())]
            for ax,(value,title,limit) in zip(axes.flat,values):
                color=panel(ax,x,y,value,title,'RdBu_r',max(limit,1e-12))
                fig.colorbar(color,ax=ax,shrink=.69)
            for ax in list(axes.flat)[len(values):]:
                ax.axis('off')
            fig.suptitle(f"{f['case']} · Origin 0 · Lead {f['lead']} · {ch} (m/s)")
            save(fig,output,'field_'+ch)
        feats=f['features']
        score=f['energy']
        local_top=score>=np.sort(score,axis=None)[-score.size//10]
        fig,axes=plt.subplots(2,3,figsize=(11,6),constrained_layout=True)
        pairs=[(feats[...,12],'Forecast vorticity (s⁻¹)',True),
               (feats[...,11],'Forecast velocity gradient (s⁻¹)',False),
               (feats[...,19],'Forecast time-change magnitude (m/s²)',False),
               (np.sqrt((r*r).mean(0)),'True residual RMS (m/s)',False),
               (local_top.astype(float),'Predicted high-energy region',False),
               (np.sqrt((c5*c5).mean(0)),'Candidate correction RMS (m/s)',False)]
        for ax,(value,title,signed) in zip(axes.flat,pairs):
            m = panel(ax,x,y,value,title,'RdBu_r' if signed else 'viridis',
                      max(np.abs(value).max(),1e-12),None if signed else 0)
            fig.colorbar(m,ax=ax,shrink=.75)
        save(fig,output,'observable')
    with np.load(stats/'phase_case.npz') as f:
        b,r,c=f['b'],f['r'],f['oracle']
        vor,vort=f['vor_b'],f['vor_truth']
        extent=max(np.abs(vor).max(),np.abs(vort).max())
        fig,axes=plt.subplots(2,3,figsize=(11,6),constrained_layout=True)
        vmax=max(np.abs(value).max() for value in (r,c,r-c))
        vv=max(np.abs(b).max(),np.abs(b+c).max())
        for ax,(value,title,limit) in zip(axes.flat,[(vort,'True vorticity',extent),(vor,'Native vorticity',extent),
                 (b[1],'Native v',vv),((b+c)[1],'Oracle corrected v',vv),
                 (c[1],'Explained residual',vmax),((r-c)[1],'Remaining residual',vmax)]):
            m=panel(ax,x,y,value,title,'RdBu_r',limit)
            fig.colorbar(m,ax=ax,shrink=.75)
        coeff=f['coeff']
        if coeff.shape[:2]==(x.shape[0]//8,x.shape[1]//8):
            axes[0,1].quiver(x[4::8,4::8],y[4::8,4::8],coeff[...,0]*.003421664,coeff[...,1]*.003421664,
                             angles='xy',scale_units='xy',scale=1,color='#252525')
        fig.suptitle(f"Selection phase Oracle · {f['case']} · Origin {f['origin']} · Lead {f['lead']}")
        save(fig,output,'phase_oracle')


def autonomous(stats,output):
    d = read_stats(stats,'autonomous_180')
    curves = d.groupby(['arm','lead'])[['mse','velocity_energy','true_energy','Q']].mean().reset_index()
    curves['energy_ratio'] = curves.velocity_energy/curves.true_energy
    marks = pd.read_csv(stats/'autonomous_paired.csv').query('window > 0')
    fig,axes = plt.subplots(2,2,figsize=(10,6.2),constrained_layout=True)
    labels = {**METHODS,'M5_native_feedback':'Candidate / Native feedback'}
    palette = {**COLORS,'M5_native_feedback':'#d69e2e'}
    for arm, group in curves.groupby('arm',sort=True):
        color = palette[arm]
        for ax,key in zip((axes[0,0],axes[1,0],axes[1,1]), ('mse','energy_ratio','Q')):
            ax.plot(group.lead,group[key],color=color,label=labels[arm])
            ax.set(xlabel='Autonomous Lead', xlim=(1,180))
        z = marks[marks.arm==arm]
        if len(z):
            axes[0,1].plot(z.window,z.gain_pct,color=color,label=labels[arm])
            axes[0,1].fill_between(z.window.to_numpy(),z.lower95.to_numpy(),z.upper95.to_numpy(),
                                   color=color,alpha=.11)
    for axis,label in zip(axes.flat,('Physical MSE (m²/s²)','MSE reduction vs. Native (%)',
                                    'Velocity energy / measured energy','Correction energy Q (m²/s²)')):
        axis.set_ylabel(label)
    axes[0,1].set(xlabel='Feedback window (20 frames)',xticks=list(range(1,10)))
    axes[0,1].axhline(0,color='black',lw=.7,alpha=.7)
    axes[0,0].legend(fontsize=7,frameon=False,ncol=2)
    save(fig,output,'autonomous_180')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('statistics',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    curves(args.statistics,args.output)
    fields(args.statistics,args.output)
    if (args.statistics/'autonomous_paired.csv').is_file():
        autonomous(args.statistics,args.output)


if __name__=='__main__':
    main()
