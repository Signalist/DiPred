"""Summarize frozen outer replays and matching parent arms at trajectory resolution."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path('research/feedback_identification')
out=root/'experiments/outer'
out.mkdir(parents=True,exist_ok=True)
protocol=json.loads((root/'eval_protocol/manifest.json').read_text())
scores=Path('research/output_calibration/results/scores')
arms=('Native','C0','map','linear','cosa','cross','prior','hold')
columns=['domain','name','role','seed','k','ch']
def collect(entries):
    windows=[];frames=[];alignment=[]
    def append(keys,arm,lead,m,v,i):
        for ch in range(2):
            r=dict(**keys,ch=ch,method=arm)
            x=lead[ch]
            windows.append(dict(**r,mse=x.mean(),mean=m[ch],fluct=v[ch],internal=i[ch],boundary=x[0],
                                near=x[:20].mean(),mid1=x[20:40].mean(),mid2=x[40:100].mean(),far=x[100:].mean()))
            frames.append(pd.DataFrame(dict(**r,lead=np.arange(1,201),mse=x)))
    for stage,methods in entries.items():
        for item in (r for r in protocol['files'] if r['stage']==stage):
            name,role,domain=item['name'],item['role'],item['domain']
            for seed in (42,7,109):
                prefix=scores/role/str(seed)
                t=pd.read_csv(prefix/(name+'.csv.gz'))
                with np.load(prefix/(name+'.npz')) as f:
                    lead=f['lead']; parts=f['parts'];names=list(f['part_names'])
                for idx,r in t[t.arm.isin(arms)].iterrows():
                    q=parts[idx,0]
                    append(dict(domain=domain,name=name,role=role,seed=seed,k=r.k,stage=stage),r.arm,lead[idx,:,:,0],
                           q[:,names.index('mean_mse')],q[:,names.index('var_mse')],q[:,names.index('internal_mse')])
        for method,path in methods.items():
            dest=Path(path)
            tab=pd.read_csv(dest/'scores.csv.gz')
            l=np.load(dest/'lead.npz')['mse']
            for index,(_,pair) in enumerate(tab.groupby(['domain','name','role','seed','k'],sort=False)):
                assert list(pair.ch)==[0,1]
                append(dict(**pair.iloc[0][columns[:-1]].to_dict(),stage=stage),method,l[index],pair['mean'].values,
                       pair.fluct.values,pair.internal.values)
                for _,r in pair.iterrows():
                    alignment.append(dict(**r[columns].to_dict(),method=method,stage=stage,
                                          twice_dot=2*r.alignment,energy=r.energy))
    return pd.DataFrame(windows),pd.concat(frames,ignore_index=True),pd.DataFrame(alignment)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('sources'); opt=ap.parse_args();entries=json.loads(Path(opt.sources).read_text())
    w,l,a=collect(entries)
    w.to_csv(out/'window-channel.csv.gz',index=False);l.to_csv(out/'frame-channel.csv.gz',index=False)
    a.to_csv(out/'direction.csv.gz',index=False)
    indices=['stage','method','domain']
    fields=['mse','mean','fluct','internal','boundary','near','mid1','mid2','far']
    pieces=[]
    for label,part in [('all',w),('cold',w[w.k==0]),('feedback',w[w.k>0])]:
        z=part.groupby(indices+['name','seed'])[fields].mean()
        z.reset_index().assign(windows=label).to_csv(out/('trajectory-seed-'+label+'.csv.gz'),index=False)
        z=z.groupby(indices+['name']).mean().groupby(indices).mean().reset_index()
        ref=z[z.method=='prior'].set_index(['stage','domain'])
        for key in fields:
            z[key+'_ratio']=z[key]/[ref.loc[(r.stage,r.domain),key] for r in z.itertuples()]
        pieces.append(z.assign(windows=label))
    pd.concat(pieces).to_csv(out/'domains.csv',index=False)
    rng=np.random.default_rng(822)
    tr=w.groupby(indices+['name']).mse.mean().unstack('method')
    intervals=[]
    for (stage,domain),frame in tr.groupby(level=['stage','domain']):
        for model in entries[stage]:
            for base in arms+tuple(x for x in entries[stage] if x!=model):
                pair=frame[[model,base]].to_numpy()
                ix=rng.integers(len(pair),size=(5000,len(pair)))
                u,v=pair[ix].mean(1).T
                lo,hi=np.quantile(100*(1-u/v),[.025,.975])
                intervals.append(dict(stage=stage,domain=domain,method=model,baseline=base,
                    gain=100*(1-pair[:,0].mean()/pair[:,1].mean()),low=lo,high=hi,wins=int((pair[:,0]<pair[:,1]).sum()),files=len(pair)))
    pd.DataFrame(intervals).to_csv(out/'paired.csv',index=False)
    for (stage,domain),block in l.groupby(['stage','domain']):
        z=block.groupby(['method','name','lead']).mse.mean().groupby(['method','lead']).mean().unstack(0)
        show=['prior','linear','map']+list(entries[stage])
        for kind in ['mse','gain']:
            y=z[show] if kind=='mse' else 100*(1-z[show].div(z.prior,axis=0))
            fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
            y.plot(ax=ax,lw=1.3);ax.set_xlabel('Lead (frames)')
            ax.set_ylabel('Physical u/v MSE' if kind=='mse' else 'MSE reduction vs prior (%)')
            ax.set_title(stage+' / '+domain);ax.legend(ncol=3,fontsize=8)
            fig.savefig(out/(stage+'-'+domain+'-'+kind+'.png'),dpi=120);plt.close(fig)
if __name__=='__main__':
    main()

