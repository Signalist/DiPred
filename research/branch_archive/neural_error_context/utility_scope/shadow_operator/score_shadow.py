"""Source-only field comparisons, file-clustered gain and actual 20-lead curves."""
import argparse,json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from shadow_data import HERE,sha,V5,torch
import sys
sys.path.insert(0,str(V5/'signed/mixed_source'))
from source_intervals import circle

def source_files():
    ref=pd.read_csv(HERE.parent/'fixed_history/source_windows.csv.gz')
    keys=['role','domain','file','origin','rate'];cols=keys+['arm','mse']
    ref=ref[ref.arm.isin(['full_center','full_signed_42','history_signed_42','history_center'])][cols]
    for role in ['source_selection','sim_validation']:
        f=pd.read_csv(HERE.parent/'controls'/(f'matched_{role}_windows.csv.gz'))
        f=f[f.arm.str.contains('affine')].copy();ref=pd.concat([ref,f[cols]])
    return ref

def main():
    raw=[];curves=[];reports=[]
    for center,folder in [('fforma6',HERE),('strong',HERE/'strong')]:
        if not (folder/'runs.jsonl').exists():continue
        models={}
        for line in (folder/'runs.jsonl').read_text().splitlines():
            r=json.loads(line);tag=r['tag'];assert tag not in models
            ck=torch.load(folder/(tag+'.pt'),map_location='cpu');assert sha(folder/(tag+'.pt'))==r['weights']
            models[tag]=dict(sha256=r['weights'],step=ck['step'],budget=r['steps'],arm=r['arm'])
            d=pd.read_csv(folder/(tag+'_windows.csv'));raw.append(d.assign(arm=center+'_'+tag)[['role','domain','file','origin','rate','arm','mse']]);lead=pd.read_csv(folder/(tag+'_leads.csv.gz'));lead['arm']=center+'_'+tag;curves.append(lead)
            if tag=='adapt_42_900':
                for k,label in [('fforma6',center+'_anchor'),('native','native')]:
                    raw.append(d.rename(columns={k:'score'}).assign(arm=label)[['role','domain','file','origin','rate','arm','score']].rename(columns={'score':'mse'}))
        manifest=dict(center=center,models=models,source_only=True,sha_code=sha(HERE/'shadow_net.py'),source_identities={r:sha(folder/(r+'_identity.json')) for r in ('fit','sim_fit','source_selection','sim_validation')})
        (folder/'freeze.json').write_text(json.dumps(manifest,indent=2)+'\n')
    raw.append(source_files());d=pd.concat(raw).drop_duplicates(['role','domain','file','origin','rate','arm']);k=['role','domain','file']
    files=d.groupby(k+['arm']).mse.mean().reset_index();files.to_csv(HERE/'source_file_scores.csv',index=False);dom=files.groupby(['role','domain','arm']).mse.mean().reset_index();dom.to_csv(HERE/'source_domain_scores.csv',index=False);side=dom.groupby(['role','arm']).mse.mean().unstack('role');side['equal_sides']=side.mean(1);side.to_csv(HERE/'source_scores.csv')
    pairs=[]
    for s in sorted(set(x['arm'].iloc[0] for x in raw if len(x))):
        if 'adapt_' not in s and s!='strong_no_update_42_900':continue
        a=files[files.arm==s].set_index(k)
        for arm,z in files.groupby('arm'):
            if arm==s:continue
            tb=pd.concat([a.mse.rename('modelrisk'),z.set_index(k).mse.rename('reference')],axis=1).dropna().reset_index()
            for role in ['all','source_selection','sim_validation']:pairs.append(dict(model=s,ref=arm,role=role,**circle(tb,role)))
    pd.DataFrame(pairs).to_csv(HERE/'source_pairs.csv',index=False)
    vals=pd.concat(curves);assert vals.groupby(['role','domain','file','origin','rate','arm']).lead.nunique().eq(20).all()
    dst=vals.groupby(['role','domain','arm','file','lead']).mse.mean().groupby(level=[0,1,2,4]).mean().reset_index()
    split=vals[vals.arm=='fforma6_adapt_42_900']
    for k,tag in [('native','native'),('fforma6','FFORMA6')]:
        extra=split.groupby(['role','domain','file','lead'])[k].mean().groupby(level=[0,1,3]).mean().rename('mse').reset_index().assign(arm=tag);dst=pd.concat([dst,extra])
    if 'strong_adapt_42_900' in set(vals.arm):
        g=vals[vals.arm=='strong_adapt_42_900'];extra=g.groupby(['role','domain','file','lead']).fforma6.mean().groupby(level=[0,1,3]).mean().rename('mse').reset_index().assign(arm='FixedHistory');dst=pd.concat([dst,extra])
    base=dst[dst.arm=='native'][['role','domain','lead','mse']].rename(columns={'mse':'native'});dst=dst.merge(base,on=['role','domain','lead'],validate='many_to_one');dst['reduction']=100*(1-dst.mse/dst.native);dst.to_csv(HERE/'measured_leads.csv',index=False)
    styles={'native':'Native','FFORMA6':'FFORMA6','FixedHistory':'Strong history','fforma6_adapt_42_900':'FFORMA + update','fforma6_no_update_42_900':'FFORMA, no update','strong_adapt_42_900':'Strong + update','strong_no_update_42_900':'Strong, no update','strong_history_active_42_900':'Strong, history only'}
    for domain,z in dst.groupby('domain'):
        for key,label,unit in [('mse','Physical MSE (×10⁻⁶)',1e6),('reduction','MSE reduction from Native (%)',1)]:
            fig,ax=plt.subplots(figsize=(10,4))
            for arm,name in styles.items():
                rows=z[z.arm==arm].sort_values('lead')
                if len(rows):assert len(rows)==20;ax.plot(rows.lead,unit*rows[key],label=name)
            ax.set(xlabel='Physical frame lead',ylabel=label,title=domain.replace('_',' '));ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=4);fig.tight_layout();fig.savefig(HERE/(domain+'_'+key+'.png'),dpi=120);plt.close(fig)
if __name__=='__main__':main()
