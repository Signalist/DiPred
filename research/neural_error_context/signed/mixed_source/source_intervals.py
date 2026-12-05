"""Stratified paired source file bootstrap preserving exactly equal side and domain weight."""
import numpy as np,pandas as pd
from pathlib import Path
from io_mixed import HERE

def circle(rows,kind='all'):
    samples={}
    for (role,domain),part in rows.groupby(['role','domain']):
        v=part[['modelrisk','reference']].to_numpy();ix=np.random.default_rng(22031+sum(map(ord,role+domain))).integers(0,len(v),(5000,len(v)));samples[role,domain]=(v.mean(0),v[ix].mean(1))
    roles=sorted(set(a for a,b in samples));means=[];boots=[]
    for r in roles:
        if kind!='all' and r!=kind:continue
        ids=[k for k in samples if k[0]==r];means.append(np.mean([samples[k][0] for k in ids],0));boots.append(np.mean([samples[k][1] for k in ids],0))
    a,b=np.mean(means,0);v=np.mean(boots,0);ci=np.percentile(100*(1-v[:,0]/v[:,1]),[2.5,97.5]);return dict(mse=a,ref_mse=b,gain=100*(1-a/b),lo=ci[0],hi=ci[1])

def main():
    tables=[]
    for f in HERE.glob('*_source.csv'):
        t=f.name[:-11]
        if not t.startswith('mixed_'):continue
        d=pd.read_csv(f);name,seed,_=t.rsplit('_',2);tables.append(d.assign(model=name,seed=int(seed)))
    df=pd.concat(tables,ignore_index=True);baseline=df[df.model=='mixed_signed'].drop_duplicates(['role','domain','file','origin','rate','seed']);ks=['role','domain','file','seed'];bc=baseline.groupby(ks)[['q','h','empirical','spectral']].mean().stack().rename('mse').reset_index().rename(columns={'level_4':'model'});fit=df.groupby(ks+['model']).mse.mean().reset_index();origin_path=HERE/'data_rep_source_windows.csv.gz';fixed=pd.read_csv(origin_path if origin_path.exists() else HERE/'original_cross_windows.csv.gz');fixed=fixed[fixed.tag.str.match(r'^original_signed_\d+_1500$')].copy();fixed['seed']=fixed.tag.str.extract(r'^original_signed_(\d+)_').astype(int);fixed=fixed.groupby(ks).mse.mean().reset_index().assign(model='original_signed');f=pd.concat([fit,bc,fixed]);primary=f[f.model=='mixed_signed'];results=[]
    for name,ref in f.groupby('model'):
        if name=='mixed_signed':continue
        paired=primary.merge(ref,on=ks,suffixes=('_a','_r'));p=paired.groupby(ks[:3])[['mse_a','mse_r']].mean().reset_index().rename(columns={'mse_a':'modelrisk','mse_r':'reference'});seeds=sorted(set(paired.seed))
        for population in ['all','source_selection','sim_validation']:results.append(dict(model='mixed_signed',ref=name,seeds=','.join(map(str,seeds)),cohort=population,files=len(p if population=='all' else p[p.role==population]),**circle(p,population)))
    pd.DataFrame(results).to_csv(HERE/'source_file_intervals.csv',index=False)
if __name__=='__main__':main()
