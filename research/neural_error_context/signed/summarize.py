"""Pair original files, preserve baselines and plot all real leads without interpolation."""
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paths import HERE,TRANSFER

PHASES=('confirm','foil','reserve','settings','paired')
CORE=['native','simple_refit','spatial_difference','wide_flow','strong','biv','empirical','history','signed','raw','square','mispair','xonly','gate_only','direct','proxy_signed','proxy_raw','proxy_square','proxy_mispair','proxy_xonly','learned_combination']

def pair(a,b):
    tbl=pd.concat([a,b],axis=1,join='inner').dropna();v=tbl.to_numpy();g=100*(1-v[:,0].mean()/v[:,1].mean());ii=np.random.default_rng(762).integers(0,len(v),(3000,len(v)));boot=100*(1-v[ii,0].mean(1)/v[ii,1].mean(1));lo,hi=np.quantile(boot,[.025,.975]);return dict(files=len(v),wins=int((v[:,0]<v[:,1]).sum()),candidate=v[:,0].mean(),comparator=v[:,1].mean(),gain=g,lo=lo,hi=hi)

def main():
    parts=[]
    for ph in PHASES:
        for name,tag in [('point',{'wide32_42':'wide_flow','difference':'spatial_difference'}),('path_leads',{'simple_refit':'simple_refit'}),('global_leads',{'full_42':'learned_combination'}),('registered_leads',{'no_backtest_42':'no_backtest','backtest_42':'H_explicit'})]:
            p=TRANSFER/(ph+'_'+name+'.csv.gz')
            if not p.exists():continue
            d=pd.read_csv(p);d=d[d.arm.isin(tag)].copy();d['arm']=d.arm.map(tag);d=d.rename(columns={'split':'domain'});d['phase']=ph
            if 'reference' in d:d=d[d.reference=='direct']
            parts.append(d)
    for family in ['e2','a2']:
        r=pd.read_csv(HERE/(family+'_leads.csv.gz'));tags={tag:cfg['arm'] for tag,cfg in json.loads((HERE/(family+'_freeze.json')).read_text())['models'].items()};new=r[r.arm.isin(tags)].copy();new['seed']=new.arm.str.extract(r'_(\d+)_\d+$').astype(int);new['arm']=new.arm.map(tags);parts.append(new);parts.append(r[~r.arm.isin(tags)])
    cols=['phase','domain','file','origin','arm','lead'];d=pd.concat(parts,ignore_index=True);d['seed']=d.seed.fillna(0).astype(int);d=d.drop_duplicates([*cols,'seed']);line=pd.read_csv(TRANSFER/'field_file_lineage.csv').rename(columns={'split':'domain'});d=d.drop(columns='unique').merge(line[['phase','domain','file','unique_content_in_sequence']],on=['phase','domain','file'],validate='many_to_one')
    assert (d.groupby([*cols[:-1],'seed']).lead.nunique()==20).all();d=d.rename(columns={'unique_content_in_sequence':'unique'});meta=['phase','domain','arm','file','origin','seed','unique'];mvars=['mse','mean_field','dynamic','lag1','lag4','fluct_corr','fluctuation']
    g=d.groupby(meta)[mvars].mean();g['first']=d[d.lead==1].groupby(meta).mse.mean();g['first5']=d[d.lead<=5].groupby(meta).mse.mean();g['last5']=d[d.lead>=16].groupby(meta).mse.mean();g=g.reset_index();g.to_csv(HERE/'all_windows_seed.csv.gz',index=False)
    per=g.groupby(['phase','domain','arm','file','unique']).mean(numeric_only=True).reset_index();per.to_csv(HERE/'all_file_risks.csv.gz',index=False);out=[]
    for subset,ss in [('registered',per),('unique',per[per.unique])]:
        for (ph,dom),dd in ss.groupby(['phase','domain']):
            for metric in ['mse','dynamic','lag1','lag4','first','first5','last5']:
                piv=dd.pivot(index='file',columns='arm',values=metric)
                for arm in ['signed','proxy_signed']:
                    for ref in CORE:
                        if ref not in (arm,) and ref in piv:out.append(dict(scope=subset,phase=ph,domain=dom,arm=arm,ref=ref,metric=metric,**pair(piv[arm],piv[ref])))
    pd.DataFrame(out).to_csv(HERE/'file_pairs.csv',index=False)
    curves=d[d.unique].groupby(['phase','domain','arm','file','lead']).mse.mean().groupby(level=[0,1,2,4]).mean().reset_index();native=curves[curves.arm=='native'].drop(columns='arm').rename(columns={'mse':'native'});curves=curves.merge(native,on=['phase','domain','lead']);curves['gain_native']=100*(1-curves.mse/curves.native);curves.to_csv(HERE/'measured_curves.csv',index=False)
    names={'native':'Native','empirical':'Inverse error','history':'H','simple_refit':'SimpleRes','biv':'BIV','signed':'Signed operator','raw':'Raw support','proxy_signed':'Learned proxy'}
    for dom,t in curves[curves.phase=='paired'].groupby('domain'):
        for key,axis in [('mse','Physical MSE (×10⁻⁶)'),('gain_native','Reduction vs Native (%)')]:
            fig,ax=plt.subplots(figsize=(10,4));ax.set_title(dom.replace('_',' '));ax.set_xlabel('Forecast step');ax.set_ylabel(axis)
            for arm,label in names.items():
                b=t[t.arm==arm].sort_values('lead');assert len(b)==20;ax.plot(b.lead,b[key]*(1e6 if key=='mse' else 1),label=label,marker='o',ms=2)
            ax.set_xticks([1,4,8,12,16,20]);ax.legend(ncol=4,fontsize=8);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(HERE/f'paired_{dom}_{key}.png',dpi=125);plt.close(fig)
    # Thresholds are inherited prefix-only persistence diagnoses. No new strata tune outputs.
    stats=[]
    for ph in ['settings','paired']:
        old=pd.read_csv(TRANSFER/f'{ph}_observed_regime.csv').rename(columns={'split':'domain'});z=g[g.unique & (g.phase==ph)].merge(old[['domain','file','origin','last_wins_on_prefix']],on=['domain','file','origin'],validate='many_to_one');sub=z.groupby(['domain','arm','last_wins_on_prefix','file']).mse.mean().reset_index()
        for (domain,last),a in sub.groupby(['domain','last_wins_on_prefix']):
            tab=a.pivot(index='file',columns='arm',values='mse')
            for ref in ['raw','empirical','history','biv']:stats.append(dict(phase=ph,domain=domain,last_wins=last,ref=ref,**pair(tab.signed,tab[ref])))
    pd.DataFrame(stats).to_csv(HERE/'observed_persistence_pairs.csv',index=False)
if __name__=='__main__':main()
