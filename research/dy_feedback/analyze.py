"""Summarize physical errors, paired by trajectory with equal weight per training seed."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import OUT, read_json

METRICS = ['mse','energy','alignment','true_energy','increment_mse','hf_mse','change_mse',
           'd_rms','state_rms','endpoint_rms']


def save(table, name):
    table.to_csv(OUT/name,index=False)


def decompose(table):
    table = table.copy()
    table['energy_minus_alignment'] = table.energy-table.alignment
    table['cosine'] = table.alignment / (2*np.sqrt(table.energy*table.true_energy)).replace(0,np.nan)
    table['rms_ratio'] = np.sqrt(table.energy/table.true_energy)
    return table


def comparisons(trajectories):
    contrasts = [('A-self','A-teacher'),('B-each','B-final'),('B-each','B-single'),
                 ('B-final','B-single'),('B-each','IF-single'),('DY-path-joint','IF-single')]
    refs=['Backbone','SimpleRes','C0','IF-single']
    contrasts+= [(a,b) for a in trajectories.method.unique() for b in refs if a!=b]
    if 'B-each-joint' in set(trajectories.method):
        contrasts.append(('B-each-joint','B-final-joint'))
    result=[]
    for (role), role_rows in trajectories.groupby('role'):
        for a,b in dict.fromkeys(contrasts):
            sub=role_rows[role_rows.method.isin([a,b])]
            for seed,table in [('pooled',sub),*sub.groupby('seed')]:
                v=table.pivot_table(index='file',columns='method',values='mse')[[a,b]].to_numpy()
                rng=np.random.default_rng(622)
                idx=rng.integers(len(v),size=(5000,len(v)))
                av=v[idx].mean(1)
                gain=100*(1-v[:,0].mean()/v[:,1].mean())
                interval=np.percentile(100*(1-av[:,0]/av[:,1]),[2.5,97.5])
                result.append(dict(role=role,seed=seed,method=a,reference=b,gain_pct=gain,
                                   lo=interval[0] if len(v)>1 else np.nan,
                                   hi=interval[1] if len(v)>1 else np.nan,
                                   improved=int((v[:,0]<v[:,1]).sum()),trajectories=len(v)))
    save(pd.DataFrame(result),'paired.csv')


def main():
    datasets=['selection','assessment','cross_Re','same_Re']
    raw=pd.concat([pd.read_csv(OUT/(s+'.csv.gz')) for s in datasets],ignore_index=True)
    assert (raw.mse-raw.true_energy-raw.energy+raw.alignment).abs().max()<1e-8
    keys=['role','method','seed','round','file']
    case_lead=raw.groupby(keys+['re_group','lead'],as_index=False)[METRICS].mean()
    curves=case_lead.groupby(keys[:4]+['lead'],as_index=False)[METRICS].mean()
    bb=curves[curves.method=='Backbone'][['role','seed','lead','mse']].rename(columns={'mse':'base'})
    curves=curves.merge(bb,on=['role','seed','lead'])
    curves['gain_vs_backbone_pct']=100*(1-curves.mse/curves.base)
    save(decompose(curves),'round_leads.csv')
    cases=case_lead.groupby(keys+['re_group'],as_index=False)[METRICS].mean()
    last=case_lead[case_lead.lead==20][keys+['mse']].rename(columns={'mse':'endpoint_mse'})
    cases=cases.merge(last,on=keys)
    save(decompose(cases),'trajectory_rounds.csv')
    save(decompose(cases.groupby(keys[:4]+['re_group'],as_index=False)[METRICS+['endpoint_mse']].mean()),
         'reynolds_rounds.csv')
    final=cases[cases['round']==cases.groupby(['role','method','seed'])['round'].transform('max')]
    seed_scores=final.groupby(keys[:3],as_index=False)[METRICS+['endpoint_mse']].mean()
    save(decompose(seed_scores),'seed_scores.csv')
    summary=decompose(seed_scores.groupby(['role','method'],as_index=False)[METRICS+['endpoint_mse']].mean())
    summary['seed_sd_mse']=seed_scores.groupby(['role','method']).mse.std().to_numpy()
    save(summary,'summary.csv')
    comparisons(final)
    # Adjacent-round changes, first averaged within each trajectory.
    cases=cases.sort_values(['role','method','seed','file','round'])
    grp=cases.groupby(['role','method','seed','file'])
    cases['delta_d']=grp.d_rms.diff()
    cases['delta_p']=grp.mse.diff()
    changes=cases.dropna(subset=['delta_d'])
    associations=[]
    for (role,method,seed),frame in changes.groupby(['role','method','seed']):
        associations.append(dict(role=role,method=method,seed=seed,
                                 paired_changes=len(frame),
                                 fraction_d_and_p_grow=((frame.delta_d>0)&(frame.delta_p>0)).mean(),
                                 correlation=frame.delta_d.corr(frame.delta_p)))
    save(pd.DataFrame(associations),'consistency_changes.csv')
    plot(curves,summary,datasets)
    print(summary[summary.role=='cross_Re'][['method','mse','endpoint_mse','energy','alignment']].to_string(index=False))


def plot(curves,summary,datasets):
    methods=list(summary.method.unique())
    colors={name:plt.cm.tab20(i*2%20) for i,name in enumerate(methods)}
    for metric,name,ylabel in [('mse','lead_mse','Physical velocity MSE'),
                               ('gain','lead_gain','Reduction vs backbone (%)')]:
        fig,axes=plt.subplots(2,2,figsize=(13,8))
        for ax,role in zip(axes.flat,datasets):
            frame=curves[curves.role==role]
            for method in methods:
                sub=frame[frame.method==method]
                sub=sub[sub['round']==sub['round'].max()].groupby('lead').mean(numeric_only=True)
                y=sub.mse if metric=='mse' else 100*(1-sub.mse/sub.base)
                ax.plot(sub.index,y,color=colors[method],label=method,
                        ls='--' if method in ['DY-path-joint','B-final','SimpleRes','B-single'] else '-')
            ax.set(title=role,xlabel='Forecast lead',ylabel=ylabel,xticks=[1,5,10,15,20])
            ax.grid(alpha=.2)
        fig.legend(*axes.flat[0].get_legend_handles_labels(),ncol=5,loc='lower center',fontsize=9)
        fig.tight_layout(rect=[0,.08,1,1])
        fig.savefig(OUT/(name+'.png'),dpi=150)
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for method in ['A-self','A-teacher','B-each','B-final','DY-path-joint','B-single','IF-single']:
        sub=curves[(curves.role=='cross_Re')&(curves.method==method)]
        for ax,tab,title in [(axes[0],sub,'20-frame MSE'),(axes[1],sub[sub.lead==20],'Endpoint MSE')]:
            j=tab.groupby('round').mse.mean()
            ax.plot(j.index,j,marker='o',label=method,color=colors[method])
            ax.set(xlabel='F call',ylabel=title,xticks=[1,2,3,4])
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,fontsize=8)
    fig.tight_layout(rect=[0,.13,1,1])
    fig.savefig(OUT/'rounds.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    main()
