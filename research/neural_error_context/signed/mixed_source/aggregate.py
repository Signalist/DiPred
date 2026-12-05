"""Compare full-window physical risk and dynamic diagnostics by original file across seeds."""
import argparse,json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from io_mixed import HERE,TRANSFER,SIGNED
import importlib.util
spec=importlib.util.spec_from_file_location('signed_tables',SIGNED/'summarize.py')
other=importlib.util.module_from_spec(spec);spec.loader.exec_module(other);pair=other.pair

def contract(tag):
    if tag.startswith(('mixed_','original_')):
        method,seed,steps=tag.rsplit('_',2);return method,int(seed)
    return tag,0

def main():
    blocks=[];align=[];source=[]
    for ph in ('priority','first','controls','data_rep'):
        f=HERE/(ph+'_development_leads.csv.gz');a=HERE/(ph+'_alignment.csv.gz')
        if not f.exists() or not a.exists():continue
        d=pd.read_csv(f);blocks.append(d);align.append(pd.read_csv(a))
    d=pd.concat(blocks,ignore_index=True).drop_duplicates(['arm','phase','domain','file','origin','lead']);al=pd.concat(align,ignore_index=True).drop_duplicates(['tag','phase','domain','file','origin']);al[['model','seed']]=pd.DataFrame(al.tag.map(contract).tolist(),index=al.index)
    for model in HERE.glob('*_source.csv'):
        tag=model.name[:-11];method,seed=contract(tag);source.append(pd.read_csv(model).assign(model=method,seed=seed))
    ss=pd.concat(source,ignore_index=True);ss.groupby(['role','domain','model','seed','file']).mean(numeric_only=True).groupby(level=[0,1,2,3]).mean().to_csv(HERE/'source_by_seed.csv')
    baselines=[];keepers={'difference':'spatial_difference','wide32_42':'wide_flow','simple_refit':'simple_refit','native':'native','linear':'released_linear','centre':'strong_direct'}
    for phase in d.phase.unique():
        for name in ['point','path_leads']:
            p=TRANSFER/f'{phase}_{name}.csv.gz'
            if not p.exists():continue
            old=pd.read_csv(p);old=old[old.arm.isin(['simple_refit'] if name=='path_leads' else ['native','centre','difference','wide32_42','linear'])].copy()
            if 'reference' in old:old=old[old.reference=='direct']
            old['arm']=old.arm.map(keepers);old=old.rename(columns={'split':'domain'});old['phase']=phase;baselines.append(old)
    line=pd.read_csv(TRANSFER/'field_file_lineage.csv').rename(columns={'split':'domain'});old=pd.concat(baselines,ignore_index=True).merge(line[['phase','domain','file','unique_content_in_sequence']],on=['phase','domain','file'],validate='many_to_one');d=pd.concat([d,old],ignore_index=True);d[['model','seed']]=pd.DataFrame(d.arm.map(contract).tolist(),index=d.index)
    if not (HERE/'data_rep_development_leads.csv.gz').exists():d=d[d.seed.isin([0,42])]
    assert (d.groupby(['phase','domain','model','seed','file','origin']).lead.nunique()==20).all()
    k=['phase','domain','model','seed','file','unique_content_in_sequence'];metrics=['mse','mean_field','dynamic','lag1','lag4','fluctuation','fluct_corr'];g=d.groupby(k)[metrics].mean()
    for field,l,r in [('first',1,1),('first5',1,5),('last5',16,20)]:g[field]=d[d.lead.between(l,r)].groupby(k).mse.mean()
    g=g.reset_index();g.to_csv(HERE/'file_seed_risks.csv.gz',index=False);al=al[al.unique_content_in_sequence];al.groupby(['phase','domain','model','seed','file']).mean(numeric_only=True).groupby(level=[0,1,2]).mean().to_csv(HERE/'field_alignment_summary.csv')
    pairs=[]
    for scope,f in [('registered',g),('unique',g[g.unique_content_in_sequence])]:
        for (ph,dom),chunk in f.groupby(['phase','domain']):
            for metric in ['mse','mean_field','dynamic','lag1','lag4','first','first5','last5']:
                t=chunk.groupby(['file','model'])[metric].mean().unstack()
                for model in ['mixed_signed','mixed_generic','mixed_xonly','mixed_orthogonal']:
                    if model not in t:continue
                    for ref in t:
                        if ref!=model:pairs.append(dict(scope=scope,phase=ph,domain=dom,metric=metric,model=model,ref=ref,**pair(t[model],t[ref])))
    pd.DataFrame(pairs).to_csv(HERE/'trajectory_pairs.csv',index=False)
    curve=d[d.unique_content_in_sequence].groupby(['phase','domain','model','file','lead']).mse.mean().groupby(level=[0,1,2,4]).mean().reset_index();n=curve[curve.model=='native'][['phase','domain','lead','mse']].rename(columns={'mse':'native'});curve=curve.merge(n,on=['phase','domain','lead']);curve['reduction_native']=100*(1-curve.mse/curve.native);curve.to_csv(HERE/'twenty_leads.csv',index=False)
    labels={'native':'Native','simple_refit':'SimpleRes','q':'BIV','S':'Spectral history','mixed_signed':'Mixed full field','mixed_xonly':'Mixed X-only','mixed_blend':'Mixed blend','mixed_plain_s':'Mixed direct residual'}
    for dom,g in curve[curve.phase=='paired'].groupby('domain'):
        for key,ylabel in [('mse','Physical MSE (×10⁻⁶)'),('reduction_native','MSE reduction versus Native (%)')]:
            fig,ax=plt.subplots(figsize=(10,4));ax.set_xlabel('Physical frame lead');ax.set_ylabel(ylabel);ax.set_title(dom.replace('_',' '))
            for arm,name in labels.items():
                m=g[g.model==arm].sort_values('lead')
                if len(m)==0:continue
                assert len(m)==20;ax.plot(m.lead,m[key]*(1e6 if key=='mse' else 1),label=name,marker='o',ms=2)
            ax.set_xticks([1,4,8,12,16,20]);ax.grid(alpha=.2);ax.legend(ncol=4,fontsize=7);fig.tight_layout();fig.savefig(HERE/f'{dom}_{key}.png',dpi=130);plt.close(fig)
if __name__=='__main__':main()
