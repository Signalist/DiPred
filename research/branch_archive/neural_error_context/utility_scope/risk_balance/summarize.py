"""Paired file inferences and source-on-the-left, untouched destination-on-the-right comparisons."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from risk_data import HERE,HOLDS,FAMILIES,UPSTREAM

COMPARE=[('full_robust','full_erm'),('hist_robust','hist_erm'),
         ('full_robust','hist_robust'),('full_erm','hist_erm'),
         ('full_robust','history_reference'),('full_robust','native'),('full_robust','full_legacy'),
         ('full_erm','full_legacy'),('full_robust','published_affine')]


def paired(x):
    out=[]
    for model,ref in COMPARE:
        if model not in x.arm.unique() or ref not in x.arm.unique():continue
        ix=['domain','file']
        merged=x[x.arm==model].merge(x[x.arm==ref],on=ix,validate='one_to_one')
        lograt=[]
        for g,part in merged.groupby('domain'):
            rng=np.random.default_rng(5678+sum(map(ord,g)))
            vals=part[['mse_x','mse_y']].to_numpy();n=len(vals)
            b=vals[rng.integers(0,n,(5000,n))].mean(1)
            samples=np.vstack((vals.mean(0),b))
            lr=np.log(samples[:,0]/samples[:,1]);lograt.append(lr)
            gain=100*(1-np.exp(lr))
            out.append(dict(model=model,ref=ref,population=g,files=n,gain=gain[0],low=np.percentile(gain[1:],2.5),high=np.percentile(gain[1:],97.5)))
        if len(lograt)>1:
            gain=100*(1-np.exp(np.mean(lograt,0)))
            out.append(dict(model=model,ref=ref,population='equal_family',files=len(merged),gain=gain[0],
                            low=np.percentile(gain[1:],2.5),high=np.percentile(gain[1:],97.5)))
    return out


def main():
    tabs=[];acts=[]
    for p in sorted(HERE.glob('*_leads.csv.gz')):
        tabs.append(pd.read_csv(p))
    for p in sorted(HERE.glob('*_weights.csv.gz')):
        acts.append(pd.read_csv(p))
    allrows=pd.concat(tabs,ignore_index=True);pred=pd.concat(acts,ignore_index=True)
    keys=['route','seed','fold','status','domain','file','arm']
    f=allrows.groupby(keys).mse.mean().reset_index()
    if (f.route=='issued').any():
        for name,path in [('published_affine','expanded_affine_42_1200_windows.csv.gz'),('published_history','expanded_hist_affine_42_1200_windows.csv.gz')]:
            old=pd.read_csv(UPSTREAM/path).groupby(['domain','file']).mse.mean().reset_index().assign(route='issued',seed=42,fold='all',status='seen',arm=name)
            f=pd.concat((f,old),ignore_index=True)
    f.to_csv(HERE/'file_scores.csv.gz',index=False)
    d=f.groupby(keys[:-2]+['arm']).mse.mean().reset_index()
    hh=d[d.arm=='history_reference'][keys[:-2]+['mse']].rename(columns={'mse':'h'})
    d=d.merge(hh,on=keys[:-2]);d['normalized']=d.mse/d.h
    d.to_csv(HERE/'domain_scores.csv',index=False)
    v=d.groupby(['route','seed','fold','status','arm']).normalized.agg(['mean','max']).reset_index()
    v.to_csv(HERE/'included_and_held.csv',index=False)
    fi=f[f.status=='held']
    pairs=[]
    for (route,seed),g in fi.groupby(['route','seed']):
        r=paired(g);pairs+= [dict(route=route,seed=str(seed),scope='held_rotations',**z) for z in r]
    if fi.seed.nunique()>1:
        agg=fi.groupby(['route','domain','file','arm']).mse.mean().reset_index()
        for route,g in agg.groupby('route'):
            pairs += [dict(route=route,seed='mean',scope='held_rotations',**z) for z in paired(g)]
    for (route,seed),g in f[f.fold=='all'].groupby(['route','seed']):
        pairs += [dict(route=route,seed=str(seed),scope='in_family',**z) for z in paired(g)]
    pd.DataFrame(pairs).to_csv(HERE/'paired.csv',index=False)
    learn=[]
    for p in sorted(HERE.glob('*_receipt.json')):
        r=json.loads(p.read_text());curve=pd.read_csv(HERE/(r['tag']+'_curve.csv.gz'))
        last=curve[curve.step<r['selected']].tail(150);end=curve[curve.step<r['budget']].tail(150)
        for family in r['active']:
            learn.append(dict(tag=r['tag'],route=r['route'],fold=r['fold'],arm=r['arm'],seed=r['seed'],group=family,
                              update_weight=last['weight_'+family].mean(),last150_weight=end['weight_'+family].mean(),
                              effective_groups=last.effective_groups.mean(),training_mse=last['risk_'+family].mean(),selected=r['selected']))
    pd.DataFrame(learn).to_csv(HERE/'risk_weights.csv',index=False)
    ant=pred.groupby(keys)[['mse','frozen_gate_mask','recomputed_mask','component_energy','component_dot','mean_native_weight','abs_native_weight']].mean().groupby(level=[0,1,2,3,4,6]).mean().reset_index()
    ant.to_csv(HERE/'native_attribution.csv',index=False)
    dyn=allrows.groupby(keys)[['mse','mean_field','dynamic','lag1','lag4','fluct_corr','fluctuation']].mean().groupby(level=[0,1,2,3,4,6]).mean().reset_index()
    dyn.to_csv(HERE/'dynamics.csv',index=False)
    vals=allrows.groupby(keys+['lead']).mse.mean().groupby(level=[0,1,2,3,4,6,7]).mean().reset_index()
    vals.to_csv(HERE/'by_lead.csv.gz',index=False)
    for domain,z in vals[(vals.status=='held') & (vals.seed==42)].groupby('domain'):
        native=z[z.arm=='native'].sort_values('lead').mse.to_numpy()
        for key in ('mse','gain'):
            fig,ax=plt.subplots(figsize=(10,4))
            for arm in ['native','history_reference','full_erm','full_robust','hist_erm','hist_robust']:
                g=z[z.arm==arm].sort_values('lead');assert len(g)==20
                y=g.mse*1e6 if key=='mse' else 100*(1-g.mse/native)
                ax.plot(g.lead,y,label=arm.replace('_',' '))
            ax.set(xlabel='Physical forecast lead',ylabel='Physical MSE (×10⁻⁶)' if key=='mse' else 'MSE reduction vs Native (%)',title=domain.replace('_',' '))
            ax.grid(alpha=.2);ax.legend(ncol=3,fontsize=8);fig.tight_layout();fig.savefig(HERE/f'{domain}_{key}.png',dpi=120);plt.close(fig)


if __name__=='__main__':
    main()
