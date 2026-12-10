"""File-equal physical scores, paired intervals and all 20 observed leads."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'reference_error_states'
BASE=['native','simple','strong','linear']
MODELS=['native','simple','linear','strong','L','Lwide','G']

def read(name):
    return pd.read_csv(ROOT/(name+'.csv.gz'))

def matched(name):
    x=read(name)
    old=pd.read_csv(OLD/(name+'.csv.gz'))
    old=old[old.arm.isin(BASE)].copy()
    ix=['split','file','origin']
    assert set(map(tuple,old[ix].values))==set(map(tuple,x[x.split!='fit'][ix].values))
    old['task']='reference'
    return pd.concat([x,old],ignore_index=True)

def table(x,keys,cols):
    return x.groupby(keys+['file'])[cols].mean().groupby(keys).mean().reset_index()

def main():
    w=matched('windows')
    w['model']=np.where(w.task.isin(['reference','mean']),w.arm,w.task+'_'+w.arm)
    cols=['mse','first','early','late','mean_field','within','lag1','lag4','fluct_corr','pred_fluct','true_fluct','delta_power','mean_credit','amplitude_credit','shape_credit']
    table(w,['split','model'],cols).to_csv(ROOT/'performance.csv',index=False)
    w.groupby(['split','re','file','model'])[cols].mean().to_csv(ROOT/'trajectory.csv')
    pairs=[]
    rng=np.random.default_rng(1205)
    for split,df in w[w.split!='fit'].groupby('split'):
        mat=df.groupby(['file','model']).mse.mean().unstack()
        ix=rng.integers(len(mat),size=(5000,len(mat)))
        for model in mat:
            for ref in (['native'] if model.startswith('raw_') else BASE+['Lwide']):
                a,b=mat[model].to_numpy(),mat[ref].to_numpy()
                gain=100*(1-a.mean()/b.mean())
                intervals=np.percentile(100*(1-a[ix].mean(1)/b[ix].mean(1)),[2.5,97.5])
                pairs.append(dict(split=split,model=model,reference=ref,files=len(mat),gain=gain,lo=intervals[0],hi=intervals[1]))
    pd.DataFrame(pairs).to_csv(ROOT/'paired.csv',index=False)
    f=matched('frames')
    sel=f[f.task.isin(['reference','mean'])]
    lead=table(sel,['split','arm','lead'],['mse'])
    lead.to_csv(ROOT/'leads.csv',index=False)
    for split,df in lead[lead.split!='fit'].groupby('split'):
        mat=df.pivot(index='lead',columns='arm',values='mse')
        for mode in ('mse','gain'):
            fig,ax=plt.subplots(figsize=(10,4))
            data=mat*1e6 if mode=='mse' else 100*(1-mat.div(mat.native,axis=0))
            for model in MODELS:
                ax.plot(data.index,data[model],label=model,linestyle='--' if model=='G' else '-',lw=1.5)
            ax.set(xlabel='Forecast lead (frames)',ylabel='Physical MSE × 10⁶' if mode=='mse' else 'MSE reduction vs Native (%)',xticks=[1,4,8,12,16,20],title=split.replace('_',' ').title())
            ax.legend(ncol=4,fontsize=8)
            ax.grid(alpha=.2)
            fig.tight_layout()
            fig.savefig(ROOT/f'{split}_{mode}.png',dpi=140)
            plt.close(fig)
    cols=['base','power','dot','net']
    bands=table(read('bands'),['split','task','arm','region','lead','band'],cols)
    bands.to_csv(ROOT/'scale_leads.csv.gz',index=False)
    probe=table(read('source_probe'),['split','arm','lead','band'],cols)
    probe.to_csv(ROOT/'probe_leads.csv.gz',index=False)
    table(read('risk'),['split','arm'],['magnitude_mse','spatial_corr']).to_csv(ROOT/'risk_summary.csv',index=False)
    fig,axes=plt.subplots(2,1,figsize=(10,5),sharex=True,constrained_layout=True)
    ims=[]
    for ax,(task,arm) in zip(axes,[('mean','Lwide'),('nonzero','G')]):
        sub=bands.query("split=='source_selection' and region=='full' and task==@task and arm==@arm")
        val=sub.pivot(index='band',columns='lead',values='net').reindex(['DC','long','medium','short','fine'])
        val=100*val.div(sub.groupby('lead').base.sum(),axis=1)
        ims.append(val.to_numpy())
    limit=max(np.abs(m).max() for m in ims)
    for ax,arr,title in zip(axes,ims,['Lwide (source selected)','G (best nonzero checkpoint, diagnostic)']):
        im=ax.imshow(arr,aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit,extent=[.5,20.5,4.5,-.5])
        ax.set(yticks=range(5),yticklabels=['DC','≥16','8–16','4–8','<4'],ylabel='Cells',title=title)
    axes[-1].set(xlabel='Forecast lead',xticks=[1,4,8,12,16,20])
    fig.colorbar(im,ax=axes,label='Band net / total lead residual energy (%)')
    fig.savefig(ROOT/'source_scale.png',dpi=140)
if __name__=='__main__':main()
