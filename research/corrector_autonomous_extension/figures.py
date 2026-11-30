"""Figures for the resumed development-only investigation."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .data import FIG,OUT,previous,read_json

DEV='development_extended'
C=('#276883','#b95030','#2f876b','#9367a2','#a27830','#686e83')


def draw():
    FIG.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'font.size':10})
    def finish(fig,key):
        fig.tight_layout()
        fig.savefig(FIG/(key+'.png'),dpi=160,bbox_inches='tight')
        plt.close(fig)
    csv=lambda f:previous.read_csv(OUT/(f+'.csv'))
    records=[read_json(p) for p in sorted(OUT.glob('fit_*.json'))]
    fig,axs=plt.subplots(1,2,figsize=(11,4.6))
    for col,rec in zip(C,records):
        rows=rec['rows']
        axs[0].plot([r['step'] for r in rows],[r['gain_pct'] for r in rows],'.-',color=col,label=rows[0]['arm'])
    axs[0].set(title='Matched-budget CNN screening',xlabel='Updates',ylabel='MSE reduction vs same-step local head (%)')
    axs[0].axhline(0,color='black',lw=.7)
    axs[0].legend(fontsize=8)
    rows=[r for r in csv('contrasts') if r['split']==DEV and r['span']=='all' and r['control']=='A-simple']
    rows.sort(key=lambda r: float(r['pct']))
    for i,r in enumerate(rows):
        axs[1].hlines(i,float(r['lower_pct']),float(r['upper_pct']),color=C[0])
        axs[1].scatter(float(r['pct']),i,color=C[1],s=24)
    axs[1].set(yticks=range(len(rows)),yticklabels=[r['arm'] for r in rows],xlabel='MSE reduction vs A-simple (%)',title='492 windows · trajectory bootstrap')
    axs[1].axvline(0,color='black',lw=.7)
    finish(fig,'01_screening')
    lead=csv('leads')
    def vals(arm,k):
        return np.array([float(r[k]) for r in sorted((r for r in lead if r['split']==DEV and r['arm']==arm),key=lambda r:int(r['lead']))])
    shown=('TimeChannelsWide','TimeChannels1','Motion','TileReduced','WaveFrame')
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    for i,arm in enumerate(shown):
        for ax,base in zip(axs,('A-simple','Native')):
            ax.plot(range(1,21),100*(1-vals(arm,'mse')/vals(base,'mse')),'.-',label=arm,color=C[i])
            ax.set(xlabel='Lead',xticks=[1,5,10,15,20],title='Relative to '+base)
    for ax in axs:
        ax.axhline(0,color='black',lw=.7)
        ax.set_ylabel('Physical MSE reduction (%)')
    axs[-1].legend(fontsize=8)
    finish(fig,'02_all_leads')
    inter=csv('history_interventions')
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    tags=['zero','reverse','mask_last2','same_Re_other_track']
    for i,arm in enumerate(('Motion','TimeChannelsWide','TileReduced','WaveFrame')):
        rows=[next(r for r in inter if r['arm']==arm and r['condition']==t and r['lead']=='0') for t in tags]
        x=np.arange(4)+.15*(i-1.5)
        axs[0].vlines(x,[float(r['lower_pct']) for r in rows],[float(r['upper_pct']) for r in rows],color=C[i])
        axs[0].scatter(x,[float(r['pct']) for r in rows],color=C[i],label=arm,s=22)
    axs[0].set(xticks=range(4),xticklabels=['Zero','Reverse','Mask last 2','Wrong track'],title='Correct historical residual',ylabel='MSE reduction vs intervention (%)')
    axs[0].axhline(0,color='black',lw=.7)
    axs[0].legend(fontsize=8)
    score=[r for r in csv('scores') if r['split']==DEV]
    names=['A-simple','Motion','TimeChannels1','TimeChannelsWide']
    vals_=[next(r for r in score if r['arm']==arm) for arm in names]
    for j,(k,fac) in enumerate((('C',2),('U',-1),('G',1))):
        axs[1].bar(np.arange(len(names))+.24*(j-1),[float(r[k])*fac*1e6 for r in vals_],.24,color=C[j],label=('2C','−U','G')[j])
    axs[1].set(xticks=range(len(names)),xticklabels=names,title='Physical gain decomposition',ylabel='Squared velocity × 10⁶')
    axs[1].tick_params(axis='x',rotation=20)
    axs[1].legend()
    finish(fig,'03_history_gain')
    fig,axs=plt.subplots(1,2,figsize=(11,4.6))
    st={r['arm']:r for r in csv('structure') if r['split']==DEV}
    for i,arm in enumerate(('Motion','TimeChannelsWide','TileReduced','WaveFrame')):
        q=[float(st[arm][k])/float(st['R-local_MSE'][k]) for k in ('MAG','DIR','VEL','ACC')]
        axs[0].bar(np.arange(4)+.19*(i-1.5),q,.19,label=arm,color=C[i])
    axs[0].set(xticks=range(4),xticklabels=['MAG','DIR','VEL','ACC'],ylabel='Structure error / local-head error',title='Residual structure')
    axs[0].axhline(1,color='black',lw=.7)
    axs[0].legend(fontsize=8)
    time={r['arm']:r for r in csv('inference_cost')}
    for i,arm in enumerate(shown):
        r=next(v for v in score if v['arm']==arm)
        axs[1].scatter(float(time[arm]['feature_head_ms']),1e6*float(r['mse']),s=25+float(time[arm]['parameters'])/400,color=C[i],label=arm)
    axs[1].set(xlabel='Feature + head latency · batch 1 (ms)',ylabel='Physical MSE × 10⁶',title='Development accuracy and cost')
    axs[1].legend(fontsize=8)
    finish(fig,'04_structure_cost')
