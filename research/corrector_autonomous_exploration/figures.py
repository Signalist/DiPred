"""Eight figures from the archived, trajectory-equal measurements."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .common import FIG, OUT, read_csv, read_json

COLORS=['#2a6782','#c15a36','#25856f','#9365a3','#76634e']
DEV='development_extended'
HELD='historical_unique'


def read(name):
    return read_csv(OUT/(name+'.csv'))


def finish(fig,name):
    fig.tight_layout()
    fig.savefig(FIG/(name+'.png'),dpi=160,bbox_inches='tight')
    plt.close(fig)


def draw():
    FIG.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.16,'font.size':10})
    formal=read_json(OUT/'FROZEN.json')['formal']
    focus=formal[0]
    screen=read('screening_results')
    scores=read('scores')
    leads=read('leads')
    tracks=read('trajectories')
    def value(rows,scope,arm,key):
        return float(next(r[key] for r in rows if r['split']==scope and r['arm']==arm))
    names=['Transfer','Delay','DelayTransfer','BandRidge','WindowModes','PatchModes','Structure-Spatial','Structure-Time','Structure-Joint']
    fig,ax=plt.subplots(figsize=(9,5))
    matrix=[]
    for arm in names:
        rows=[r for r in screen if r['arm']==arm and (r['step']=='1000' or 'Structure' in arm or not r['step'])]
        r=rows[-1]
        matrix.append([float(r['gain_pct']),float(r['first2_gain_pct']),100*int(r['tracks_won'])/int(r['tracks'])])
    arr=np.array(matrix)
    for i,row in enumerate(arr):
        for j,v in enumerate(row):
            colour=('#deeee8' if v>=0 else '#f2ded7') if j<2 else '#e2e8f0'
            ax.add_patch(plt.Rectangle((j-.49,i-.47),.98,.94,color=colour))
            ax.text(j,i,f'{v:+.2f}%' if j<2 else f'{v:.0f}%',ha='center',va='center')
    ax.set(xlim=(-.5,2.5),ylim=(len(names)-.5,-.5),xticks=range(3),xticklabels=['Whole-window MSE gain','Lead 1–2 MSE gain','Tracks improved'],yticks=range(len(names)),yticklabels=names,title='Rapid development screening · 72 windows')
    ax.grid(False)
    ax.set_xlabel('CNN vs same-step local MSE · analytic vs 6000-step local · structure vs matched MSE')
    finish(fig,'01_screening')
    fig,ax=plt.subplots(figsize=(8,4.5))
    for col,arm in zip(COLORS,['R-local_MSE','Transfer','Delay','DelayTransfer']):
        rows=sorted([r for r in screen if r['arm']==arm],key=lambda r:int(r['step']))
        ax.plot([int(r['step']) for r in rows],[float(r['mse'])*1e6 for r in rows],'.-',label=arm,color=col)
    ax.set(xlabel='Optimizer updates',ylabel='Physical MSE × 10⁶',title='Matched learning curves on the fixed rapid cohort')
    ax.legend()
    finish(fig,'02_curves')
    fig,axs=plt.subplots(1,2,figsize=(11,4.3),sharey=True)
    for ax,split in zip(axs,(DEV,HELD)):
        for col,arm in zip(COLORS,[*formal,'Delay','A-simple','IB_EN']):
            r=sorted([x for x in leads if x['arm']==arm and x['split']==split],key=lambda x:int(x['lead']))
            ax.plot(range(1,21),[float(x['native_pct']) for x in r],'.-',label=arm,color=col)
        ax.axhline(0,color='black',lw=.7)
        ax.set(title=split,xlabel='Forecast lead',xticks=[1,5,10,15,20])
    axs[0].set_ylabel('Reduction vs Native (%)')
    axs[-1].legend(fontsize=8)
    finish(fig,'03_all_leads')
    fig,axs=plt.subplots(1,2,figsize=(10,4.4),sharey=True)
    for ax,scope in zip(axs,(DEV,HELD)):
        names=['A-simple','Delay',*formal]
        pos=np.arange(len(names))
        for j,(k,sign) in enumerate([('C',2),('U',-1),('G',1)]):
            ax.bar(pos+.22*(j-1),[1e6*sign*value(scores,scope,a,k) for a in names],.22,label=['2C','−U','G'][j],color=COLORS[j])
        ax.set(xticks=pos,xticklabels=names,title=scope)
        ax.tick_params(axis='x',rotation=18)
        ax.axhline(0,color='black',lw=.6)
    axs[0].set_ylabel('Physical squared-velocity units × 10⁶')
    axs[1].legend()
    finish(fig,'04_gain')
    fig,axs=plt.subplots(1,2,figsize=(10,4.4),sharey=True)
    metrics=read('structure')
    for ax,scope in zip(axs,(DEV,HELD)):
        pos=np.arange(4)
        for j,arm in enumerate([*formal,'R-endpoint_J4']):
            vals=[value(metrics,scope,arm,k)/value(metrics,scope,'R-local_MSE',k) for k in ('MAG','DIR','VEL','ACC')]
            ax.bar(pos+.24*(j-1),vals,.24,label=arm,color=COLORS[j])
        ax.axhline(1,color='black',lw=.8)
        ax.set(xticks=pos,xticklabels=['MAG','DIR','VEL','ACC'],title=scope)
    axs[0].set_ylabel('Structure error / local MSE-head structure error')
    axs[1].legend(fontsize=8)
    finish(fig,'05_structure')
    fig,axs=plt.subplots(1,2,figsize=(11,4.4),sharey=True)
    rows=read('history_interventions')
    names=['zero','reverse','mask_last2','same_Re_other_track']
    for ax,scope in zip(axs,(DEV,HELD)):
        for j,arm in enumerate(formal):
            subset=[next(r for r in rows if r['arm']==arm and r['split']==scope and r['lead']=='0' and r['intervention']==t) for t in names]
            x=np.arange(4)+.18*(j-.5)
            m=np.array([float(r['pct']) for r in subset])
            lo=np.array([float(r['lower_pct']) for r in subset]); hi=np.array([float(r['upper_pct']) for r in subset])
            ax.vlines(x,lo,hi,color=COLORS[j])
            ax.scatter(x,m,color=COLORS[j],label=arm,s=32)
        ax.axhline(0,color='black',lw=.7)
        ax.set(xticks=range(4),xticklabels=['Zero','Reverse','Mask last 2','Wrong track'],title=scope)
    axs[0].set_ylabel('MSE reduction with correct history (%)')
    axs[1].legend(fontsize=8)
    finish(fig,'06_history')
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    ax=axs[0]
    for j,arm in enumerate(formal):
        own={r['trajectory']:float(r['mse']) for r in tracks if r['arm']==arm and r['split']==HELD}
        other={r['trajectory']:float(r['mse']) for r in tracks if r['arm']=='A-simple' and r['split']==HELD}
        names=sorted(own)
        ax.scatter([100*(1-own[f]/other[f]) for f in names],np.arange(len(names))+.16*j,color=COLORS[j],label=arm)
    ax.set(yticks=range(len(names)),yticklabels=names,xlabel='MSE reduction vs A-simple (%)',title='Historical unique trajectories')
    ax.axvline(0,color='black',lw=.7)
    scopes=['development','development_extended','historical_test','period','period_new','period_extended','historical_unique']
    for j,arm in enumerate(formal):
        axs[1].plot([100*(1-value(scores,sc,arm,'mse')/value(scores,sc,'A-simple','mse')) for sc in scopes],range(7),'.-',color=COLORS[j],label=arm)
    axs[1].set(yticks=range(7),yticklabels=scopes,xlabel='MSE reduction vs A-simple (%)',title='Time cohorts')
    axs[1].axvline(0,color='black',lw=.7)
    axs[1].legend()
    finish(fig,'07_trajectories_time')
    fig,ax=plt.subplots(figsize=(8,4.5))
    cost=read('inference_cost')
    for j,r in enumerate(cost):
        a=r['arm']; label='R-local_MSE' if a=='Local' else a
        v=value(scores,DEV,label,'mse')*1e6
        ms=float(r['feature_and_head_ms'])
        ax.scatter(ms,v,s=35+float(r['parameters'])/220,color=COLORS[j%len(COLORS)],label=f"{a} ({int(r['parameters']):,})")
    ax.set(xlabel='Feature + head latency, batch 1 (ms)',ylabel='Development MSE × 10⁶',title='Development accuracy and incremental inference cost')
    ax.legend(title='Method (stored head coefficients)',fontsize=8)
    finish(fig,'08_cost')
