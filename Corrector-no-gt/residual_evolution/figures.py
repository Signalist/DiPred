"""Decision figure and full-horizon lead curves from release tables."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .core import ROOT,OUT

TEAL='#20757c';OCHRE='#b86b2b';BLUE='#4475ad';GREY='#777777'


def run():
    plt.rcParams.update({'font.size':10,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    ax=axes[0,0]
    pairs=pd.read_csv(OUT/'paired.csv.gz')
    sub=pairs.query("scope=='average' and metric=='mse' and method=='direction_plus' and reference=='direction_minus'").set_index('span')
    ext=pd.read_csv(OUT/'external_paired.csv.gz')
    other=ext.query("scope=='average' and metric=='mse' and method=='direction_plus' and reference=='direction_minus'").set_index('span')
    aa=sub.loc[['first20','mean200','tail200']]
    bb=other.loc[['first20','mean80']]
    for j,(v,lab,color) in enumerate([(aa,'NACA4418 development',TEAL),(bb,'Independent cylinder PIV',OCHRE)]):
        ix=np.arange(len(v))+(0 if j==0 else 3)
        ax.errorbar(v.effect,ix,xerr=[v.effect-v.low,v.high-v.effect],fmt='o',capsize=3,color=color,label=lab)
    ax.axvline(0,lw=.8,color=GREY);ax.set(yticks=range(5),yticklabels=['NACA 1–20','NACA 1–200','NACA 161–200','Cylinder 1–20','Cylinder 1–80'],
        xlabel='MSE reduction, signed increment vs. sign reversal (%)',title='A   Does the sign help on measured fields?');ax.invert_yaxis()
    ax=axes[0,1]
    res=pd.read_csv(OUT/'position_summary.csv').query("method in ['oracle','frame','prior'] and operation in ['direction','scale']")
    for i,(op,lab,c) in enumerate([('direction','Project the increment',TEAL),('scale','Match its norm only',OCHRE)]):
        d=res[res.operation==op].set_index('method').loc[['oracle','frame','prior']]
        ix=np.arange(3)+(i-.5)*.28
        ax.errorbar(ix,d.effect,yerr=[d.effect-d.low,d.high-d.effect],fmt='o',capsize=4,color=c,label=lab)
    ax.axhline(0,c=GREY,lw=.8);ax.set(xticks=range(3),xticklabels=['True space','Causal estimate','Train prior'],
        ylabel='MSE reduction on common inputs (%)',title='B   Right-side spatial projection, NACA');ax.legend(frameon=False)
    ax=axes[1,0]
    d=pd.read_csv(OUT/'controlled_summary.csv.gz')
    z=d.query("experiment=='controlled' and cohort=='confirm' and scope=='average' and backbone=='bulk' and span=='mean200'").set_index(['prob','arm'])
    for i,(arm,col,lab) in enumerate([('ordered',TEAL,'Forward only'),('even',OCHRE,'Even part'),('parity',BLUE,'Fitted even + odd')]):
        ax.bar(np.arange(2)+(i-1)*.23,[z.loc[(k,arm),'mse']*1e4 for k in [1.,.5]],.23,color=col,label=lab)
    ax.plot([.65,1.35],[z.loc[(.5,'even'),'irreducible']*1e4]*2,color='#222222',ls='--',lw=1.3,label='Twin risk floor')
    ax.set(xticks=[0,1],xticklabels=['Persistent direction','Hidden equiprobable sign'],ylabel='200-frame physical MSE × 10⁴',
           title='C   Identical histories and two possible futures');ax.legend(frameon=False,fontsize=8)
    ax=axes[1,1]
    subs=d.query("cohort=='confirm' and scope=='average' and backbone=='bulk' and span=='mean200' and prob==1")
    vals=[]
    for exp,arm in [('shear','background'),('shear','parity'),('deformation','uniform'),('deformation','mixture')]:
        vals.append(subs[(subs.experiment==exp)&(subs.arm==arm)].mse.iloc[0]*1e4)
    ax.bar([0,1,2.4,3.4],vals,color=[GREY,TEAL,GREY,BLUE],width=.68)
    ax.set(xticks=[0,1,2.4,3.4],xticklabels=['Background','Fixed basis','Uniform drift','Moving field'],
           ylabel='200-frame physical MSE × 10⁴',title='D   Transfer to spatially deforming flows')
    ax.text(.5,-.16,'First shear cohort',ha='center',transform=ax.get_xaxis_transform(),fontsize=9)
    ax.text(2.9,-.16,'New shear cohort',ha='center',transform=ax.get_xaxis_transform(),fontsize=9)
    for ax in axes.flat:ax.grid(axis='x' if ax is axes[0,0] else 'y',alpha=.16)
    fig.savefig(ROOT/'decision.png',dpi=165);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11.2,3.7),constrained_layout=True)
    for name,lab,col,sty in [('native','Backbone',GREY,'-'),('analogsplit','Background','#222222','-'),
           ('distill','Three fitted scales',OCHRE,'--'),('direction_plus','Signed increment',TEAL,':')]:
        f=pd.concat([pd.read_csv(p) for p in OUT.glob(f'frames_{name}_[0-9]*.csv.gz')])
        f=f[f.start==40].copy();f['mse']=(f.u_mse+f.v_mse)/2
        series=f.groupby('lead').mse.mean()
        axes[0].plot(series.index,series.values*1e4,label=lab,color=col,ls=sty,lw=1.1)
    axes[0].set(xlabel='Forecast lead (frames)',ylabel='Frame MSE × 10⁴',title='NACA, common 800-frame start');axes[0].legend(frameon=False,fontsize=8)
    cc=pd.read_csv(OUT/'controlled_curve_confirm.csv.gz').query("backbone=='bulk' and prob==.5")
    for arm,lab,col in [('ordered','Forward only',OCHRE),('parity','Fitted even + odd',TEAL)]:
        v=cc[cc.arm==arm];axes[1].plot(v.lead,v.risk*1e4,color=col,lw=1.,label=lab)
    axes[1].plot(v.lead,v.floor*1e4,color='#222222',ls=':',lw=1.,label='Twin risk floor')
    axes[1].set(xlabel='Forecast lead (frames)',ylabel='Frame MSE × 10⁴',title='Hidden-sign confirmation, first training fit');axes[1].legend(frameon=False,fontsize=8)
    fig.savefig(ROOT/'lead_curves.png',dpi=160);plt.close(fig)


if __name__=='__main__':run()
