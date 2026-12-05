"""Join pre-existing same-window competitors, audit fit receipts and create real-lead curves."""
from pathlib import Path
import json,re
import numpy as np
import pandas as pd
import torch
from state_data import file_hash
from adapt_model import ROOT
from adapt_train import STUDY,SOURCEMAN
from adapt_score import PHASES
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    dfiles=pd.read_csv(ROOT/'file_seed_final.csv.gz')
    cols=['phase','split','file','arm','unique']
    original=dfiles.groupby(cols)[['mse','early','late','within','lag1','lag4','issued_hull_fraction','issued_hull_net','all_hull_fraction','all_hull_net']].mean().reset_index()
    add=[];src={}
    for phase in ['source_selection',*PHASES]:
        base=ROOT.parent/'combination';extra=[]
        for prefix in ('combo','extended_matched'):
            fp=base/f'{prefix}_{phase}_windows.csv.gz'
            z=pd.read_csv(fp);src[str(fp.relative_to(ROOT.parent))]=file_hash(fp)
            if prefix=='combo':
                zs=z[z.arm.isin(['fforma11','stack11','synapse11','fforma6','cov11','level_ar','spectral'])].copy()
            else:
                zs=z[z.arm.isin(['fforma12','stack12','dense_orig','dense_stress','weighted12_42','spectral_history'])].copy()
                # Check absolute anchors before cross-stitching reports. Per-window values agree up to roundoff.
                chk=z.query("arm=='BIV'").groupby(['split','file']).mse.mean()
                ours=original[(original.phase==phase)&(original.arm=='biv')].set_index(['split','file']).mse
                ck=ours.reindex(chk.index);assert ck.notna().all() and np.max(np.abs(chk-ck))<3e-7
            zs=zs.rename(columns={'dynamic':'within'})
            extra.append(zs.groupby(cols)[['mse','early','late','within','lag1','lag4']].mean().reset_index())
        if phase in PHASES:
            for sf,arms in [('point.csv.gz',['difference','wide32_42','wide32_43','wide32_44']),('path_leads.csv.gz',['simple_refit'])]:
                fp=STUDY/f'{phase}_{sf}'
                if not fp.exists():continue
                src[str(fp.relative_to(STUDY.parent))]=file_hash(fp)
                z=pd.read_csv(fp)
                if 'reference' in z:z=z[z.reference=='direct']
                z=z[z.arm.isin(arms)].copy();z['arm']=z.arm.replace(dict.fromkeys(['wide32_42','wide32_43','wide32_44'],'wide_flow32'))
                z['phase']=phase
                zz=z.groupby(['phase','split','file','arm']).mse.mean().reset_index().merge(original[original.phase==phase][['split','file','unique']].drop_duplicates(),validate='many_to_one',on=['split','file'])
                extra.append(zz)
        add.extend(extra)
    allf=pd.concat([original,*add],ignore_index=True);allf.to_csv(ROOT/'matched_files.csv.gz',index=False)
    u=allf[allf.unique].groupby(['phase','split','arm']).mse.mean().reset_index();u.to_csv(ROOT/'matched_domain.csv',index=False)
    table=[]
    for (ph,dom),g in allf[allf.unique].groupby(['phase','split']):
        a=g.pivot(index='file',columns='arm',values='mse');ix=np.random.default_rng(193).integers(len(a),size=(6000,len(a)))
        mean_boot={c:a[c].to_numpy()[ix].mean(1) for c in a}
        for candidate in ['adapt','credit_biv','process','process_biv_long','radius_biv','process_biv_natural']:
            if candidate not in a:continue
            for b in ['history','empirical','biv','spectral_history','fforma11','fforma12','stack12','dense_orig','weighted12_42','wide_flow32','difference','simple_refit','process_noadapt_biv_long','credit_source_biv','radius_noadapt_biv','simple_reg_biv']:
                if b not in a:continue
                ca,bb=a[candidate],a[b];lo,hi=np.quantile(100*(1-mean_boot[candidate]/mean_boot[b]),[.025,.975])
                table.append(dict(phase=ph,split=dom,candidate=candidate,baseline=b,files=len(a),wins=(ca<bb).sum(),physical_mse=ca.mean(),other_mse=bb.mean(),gain=100*(1-ca.mean()/bb.mean()),lo=lo,hi=hi))
    pd.DataFrame(table).to_csv(ROOT/'matched_pairs.csv',index=False)
    fits=[]
    for p in sorted(ROOT.glob('a_*.pt')):
        ck=torch.load(p,map_location='cpu');tr=pd.read_csv(p.with_suffix('.csv'))
        assert tr.step.iloc[-1]==ck['budget']
        fits.append(dict(name=p.name,seed=ck['seed'],budget=ck['budget'],selected=ck['step'],source=ck['validation'][0],stress=ck['validation'][1],train_windows=ck['budget']*6,seconds=tr.seconds.iloc[-1],sha256=file_hash(p)))
    fits=pd.DataFrame(fits);fits.to_csv(ROOT/'run_receipts.csv',index=False)
    raw=[]
    for ph in ('source_selection','paired'):
        fs=pd.read_csv(ROOT/f'{ph}_final_leads.csv.gz');g=fs[fs.unique].groupby(['phase','split','file','lead','arm','seed']).mse.mean().groupby(['phase','split','file','lead','arm']).mean().groupby(['phase','split','lead','arm']).mean().reset_index()
        raw.append(g)
    raw=pd.concat(raw);raw.to_csv(ROOT/'curve_data.csv',index=False)
    arm_names={'biv':'BIV','history':'History','empirical':'Empirical','process_biv_long':'Reconstruction','credit_biv':'Validated update'}
    for (ph,dom),df in raw.groupby(['phase','split']):
        t=df.pivot(index='lead',columns='arm',values='mse');assert list(t.index)==list(range(1,21))
        for kind in ('mse','gain'):
            fig,ax=plt.subplots(figsize=(7.5,3),dpi=160)
            for k,l in arm_names.items():
                vals=t[k]*1e6 if kind=='mse' else 100*(1-t[k]/t.native)
                ax.plot(t.index,vals,lw=1.5,label=l)
            ax.set(xlabel='Future frame',ylabel='Physical MSE × 10⁶' if kind=='mse' else 'MSE reduction vs Native (%)',xlim=(1,20));ax.set_xticks([1,4,8,12,16,20]);ax.grid(alpha=.2);ax.legend(ncol=5,loc='upper center',bbox_to_anchor=(.5,1.17),fontsize=7,frameon=False)
            fig.subplots_adjust(top=.84,left=.13,right=.99,bottom=.20);fig.savefig(ROOT/f'C_{dom}_{kind}.png');plt.close(fig)
    receipt=dict(data={'source':file_hash(SOURCEMAN),'five_old':{p:file_hash(STUDY/f'{p}_cache.json') for p in PHASES},'lineage':file_hash(STUDY/'field_file_lineage.csv')},other_scores=src,models=len(fits),outer_updates=int(fits.budget.sum()),motion_updates=1600,e0_updates=100,
        total_steps=int(fits.budget.sum()+1700),source_only_fitting=True,sealed_panels_read=0,backbone_calls_added=0,
        strict_results=file_hash(ROOT/'realized_summary.csv'),fit_receipts=file_hash(ROOT/'run_receipts.csv'),score_freeze=file_hash(ROOT/'freeze_final.json'),paired_decoding=file_hash(ROOT/'paired_final_windows.csv.gz'))
    (ROOT/'adapt_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
if __name__=='__main__':main()
