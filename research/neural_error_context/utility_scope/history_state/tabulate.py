"""Stratified file pairing, unchanged historic source anchors and measured lead curves."""
import argparse,json,hashlib
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from local_paths import ROOT,V5,MIX,torch
from evidence import sha
from source_intervals import circle

def main():
    regs={};all_leads=[];times=[];raw=[]
    for record in (ROOT/'runs.jsonl').read_text().splitlines():
        m=json.loads(record);tag=m['tag'];p=ROOT/(tag+'.pt');ck=torch.load(p,map_location='cpu')
        assert sha(p)==m['weights'];regs[tag]=dict(file=p.name,sha256=m['weights'],step=int(ck['step']),budget=m['steps'])
        d=pd.read_csv(ROOT/(tag+'_leads.csv.gz'));assert d.groupby(['role','domain','file','origin','rate']).lead.nunique().eq(20).all()
        all_leads.append(d.assign(arm=tag));r=d.groupby(['role','domain','file']).mse.mean().reset_index();raw.append(r.assign(arm=tag))
    book=dict(models=regs,history=sha(ROOT/'history.pt'),registry_A=sha(MIX/'priority_freeze.json'),source_only=True);(ROOT/'freeze.json').write_text(json.dumps(book,indent=2)+'\n')
    all_leads=pd.concat(all_leads);reference=all_leads[all_leads.arm=='signed_42_900'];ids=['role','domain','file']
    for name in ('center','q','H','E','S','A','AX','transition','last','mean'):
        f=reference.groupby(ids)[name].mean().rename('mse').reset_index();raw.append(f.assign(arm=name))
    for f in MIX.glob('budget3000/*_source.csv'):
        d=pd.read_csv(f);raw.append(d.groupby(ids).mse.mean().reset_index().assign(arm=f.stem[:-7]))
    for role in ('source_selection','sim_validation'):
        ext=pd.read_csv(V5/'combination'/('exact_replicated_'+role+'_windows.csv.gz'))
        # One row per source origin. Match source files first and retain only the frozen library/fixed baselines.
        ext=ext[ext.arm.isin(['exact12_42','normalized12_42','native'])].rename(columns={'split':'domain'})
        ext['role']=role
        if role=='source_selection':ext['domain']='source'
        for name,z in ext.groupby('arm'):
            agg=z.groupby(ids).mse.mean().reset_index();k=reference[reference.role==role][ids].drop_duplicates().merge(agg,on=ids,validate='one_to_one')
            assert len(k)==len(reference[reference.role==role][['domain','file']].drop_duplicates())
            raw.append(k.assign(arm=name))
    files=pd.concat(raw).drop_duplicates(ids+['arm']);files.to_csv(ROOT/'source_file_scores.csv',index=False)
    dom=files.groupby(['arm','role','domain']).mse.mean().reset_index();dom.to_csv(ROOT/'source_domains.csv',index=False);s=dom.groupby(['arm','role']).mse.mean().unstack();s['mean_sides']=s.mean(1);s.to_csv(ROOT/'source_scores.csv')
    dis=[]
    for candidate in [x for x in regs if x.startswith('signed')]:
        cols=['role','domain','file'];a=files[files.arm==candidate][cols+['mse']].rename(columns={'mse':'modelrisk'})
        for ref,part in files.groupby('arm'):
            if ref==candidate:continue
            rr=a.merge(part.rename(columns={'mse':'reference'}),on=cols)
            for cohort in ['all','source_selection','sim_validation']:dis.append(dict(arm=candidate,ref=ref,cohort=cohort,**circle(rr,cohort)))
    pd.DataFrame(dis).to_csv(ROOT/'source_pairs.csv',index=False)
    curves=all_leads.groupby(['role','domain','arm','file','lead']).mse.mean().groupby(level=[0,1,2,4]).mean().reset_index()
    ref=reference.groupby(['role','domain','file','lead'])[['A','AX','S','transition']].mean().groupby(level=[0,1,3]).mean().stack().rename('mse').reset_index().rename(columns={'level_3':'arm'})
    native=[]
    for role in ('source_selection','sim_validation'):
        saved=pd.read_csv(V5/'combination'/('exact_replicated_'+role+'_leads.csv.gz'))
        saved=saved[saved.arm=='native'].rename(columns={'split':'domain'});saved['role']=role
        if role=='source_selection':saved['domain']='source'
        keys=['role','domain','arm','file']
        saved=saved.melt(id_vars=keys,value_vars=[f'f{j:02d}' for j in range(1,21)],var_name='lead',value_name='mse')
        saved['lead']=saved.lead.str[1:].astype(int)
        native.append(saved.groupby(['role','domain','arm','file','lead']).mse.mean().groupby(level=[0,1,2,4]).mean().reset_index())
    curves=pd.concat([curves,ref,*native],ignore_index=True)
    refnative=curves[curves.arm=='native'][['role','domain','lead','mse']].rename(columns={'mse':'native'})
    curves=curves.merge(refnative,on=['role','domain','lead'],validate='many_to_one');curves['reduction']=100*(1-curves.mse/curves.native)
    curves.to_csv(ROOT/'curves.csv',index=False)
    models=[('signed_42_900','Signed'),('square_42_900','Squared'),('generic_42_900','Generic'),('no_backtest_42_900','No hindcast'),('xonly_42_900','X only'),('A','Frozen A'),('transition','History transition'),('native','Native')]
    for (role,domain),g in curves.groupby(['role','domain']):
        for metric,unit,label in [('mse',1e6,'Physical MSE (×10⁻⁶)'),('reduction',1,'MSE reduction from Native (%)')]:
            fig,ax=plt.subplots(figsize=(10,4))
            for arm,title in models:
                v=g[g.arm==arm].sort_values('lead')
                assert len(v)==20;ax.plot(v.lead,v[metric]*unit,label=title)
            ax.set(xlabel='Physical frame lead',ylabel=label,title=domain.replace('_',' '));ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=4);fig.tight_layout();fig.savefig(ROOT/(domain+'_'+metric+'.png'),dpi=120);plt.close(fig)
if __name__=='__main__':main()
