"""Verify the separately locked second panel once the official summaries and paired data exist."""
import json,sys
import numpy as np
import pandas as pd
import torch
from combine_data import ROOT,device,file_hash
from bank_twelve import AugmentedLibrary
from dense_combine import context
from weighted_twelve import DenseTwelve
from combine_audit import compare
from dataset_v5 import iterdata
P=ROOT.parent

def locked():
    mandatory=['replication_absolute.csv','band_replication_scores.csv','replication_file_pairs.csv']
    assert all((P/x).is_file() for x in mandatory),'Wait for completed replication outputs'
    main=json.loads((P/'freeze_replication.json').read_text());band=json.loads((P/'band_replication_freeze.json').read_text())
    for lock in (main,band):
        for p,h in lock['files'].items():assert file_hash(P/p)==h,p
    raw=pd.read_csv(P/'unified_replication_point.csv.gz');br=pd.read_csv(P/'band_replication_leads.csv.gz')
    ident=['domain','file','rate','origin','lead'];ids=ident+['arm']
    assert not raw.duplicated(ids).any() and not br.duplicated(ids).any()
    assert (raw.groupby(ids[:4]+['arm']).size()==20).all() and (br.groupby(ids[:4]+['arm']).size()==20).all()
    r=raw[raw.arm==main['primary']].merge(br[br.arm=='frozen_field'],on=ident,suffixes=('_m','_b'),validate='one_to_one')
    assert len(r)==len(raw[raw.arm==main['primary']])
    assert np.allclose(r.mse_m,r.mse_b,rtol=5e-5,atol=5e-10)
    new=pd.DataFrame(json.loads((P/'replication_lineage.json').read_text())['files'])
    old=pd.DataFrame(json.loads((P/'confirmation_lineage.json').read_text())['files'])
    same=new.merge(old[['domain','file']],on=['domain','file'],how='inner')
    raw=raw.merge(new[['domain','file','unique']],on=['domain','file'],validate='many_to_one')
    br=br.merge(new[['domain','file','unique']],on=['domain','file'],validate='many_to_one')
    a=pd.read_csv(P/'replication_absolute.csv')
    m=raw[raw.unique].groupby(['domain','file','arm']).mse.mean().groupby(['domain','arm']).mean().rename('raw')
    j=a[a.scope=='unique'].set_index(['domain','arm']).mse.rename('published').to_frame().join(m,how='inner')
    assert np.allclose(j.raw,j.published,rtol=1e-9,atol=1e-12)
    checks=dict(identities=len(main['files']),band_identities=len(band['files']),registered_files=len(new),unique_files=int(new.unique.sum()),
                exact_names_also_in_first=len(same),per_domain_files=new[new.unique].groupby('domain').file.nunique().to_dict(),
                independent_band_vs_official_A_lead_max_abs=float((r.mse_m-r.mse_b).abs().max()),absolute_reaggregation_max_abs=float((j.raw-j.published).abs().max()))
    return main,raw,br,checks

def paired_row(tbl,primary,base,**meta):
    r=compare(tbl[primary].values,tbl[base].values,np.random.default_rng(80112));r['gain_percent']=r.pop('rate')
    return dict(arm=primary,reference=base,**meta,**r)
def evaluate(cfg,raw,band):
    f=raw[raw.unique];b=band[band.unique]
    allrows=[];seeds=[];extra=[]
    full=[x for x in cfg['candidates'] if x.startswith('neural/mixed/signed/')]
    pairs={x:x.replace('/signed/','/xonly/') for x in full}
    common=[x for x,v in pairs.items() if v in set(f.arm)];assert len(common)>=3
    for dom,d in f.groupby('domain'):
        for cadence,ff in [(0,d),*list(d.groupby('rate'))]:
            for met in ('mse','mean_field','dynamic','lag1','lag4'):
                t=ff.groupby(['file','arm'])[met].mean().unstack()
                t['signed_seedmean']=t[common].mean(1);t['xonly_seedmean']=t[[pairs[k] for k in common]].mean(1)
                for main in ['signed_seedmean',cfg['primary']]:
                    comp=['xonly_seedmean','neural/mixed/xonly/42','neural/mixed/raw/42','neural/mixed/generic/42','neural/mixed/plain_s/42','neural/mixed/blend/42','exact12_42','weighted12_42','stack12','spectral_history','empirical','BIV','project/multi/signed/42']
                    for c in comp:
                        if c in t:allrows.append(paired_row(t,main,c,domain=dom,cadence=cadence,metric=met))
                for k in common:
                    for c in [pairs[k],'exact12_42','weighted12_42']:
                        seeds.append(paired_row(t,k,c,domain=dom,cadence=cadence,metric=met))
                for c in ['project/multi/raw_q/42','project/multi/parallel/42','project/multi/x_only/42','spectral_history','exact12_42']:
                    if 'project/multi/signed/42' in t and c in t:extra.append(paired_row(t,'project/multi/signed/42',c,domain=dom,cadence=cadence,metric=met))
    for dom,d in b.groupby('domain'):
        for cadence,ff in [(0,d),*list(d.groupby('rate'))]:
            for met in ('mse','dynamic','lag1','lag4'):
                t=ff.groupby(['file','arm'])[met].mean().unstack()
                for c in t.columns:
                    if 'band_signed_42' in t and c!='band_signed_42':
                        extra.append(paired_row(t,'band_signed_42',c,domain=dom,cadence=cadence,metric=met))
                off=f[f.domain==dom]
                if cadence:off=off[off.rate==cadence]
                cross=off.groupby(['file','arm'])[met].mean().unstack().join(t[['band_signed_42']],validate='one_to_one')
                for c in ['neural/mixed/xonly/42','anchor/multi/x_only/42','project/multi/x_only/42','project/multi/signed/42','weighted12_42','exact12_42']:
                    if c in cross:extra.append(paired_row(cross,'band_signed_42',c,domain=dom,cadence=cadence,metric=met))
    for filename,rows in [('second_file_pairs.csv',allrows),('second_seed_pairs.csv',seeds),('second_mechanism_pairs.csv',extra)]:pd.DataFrame(rows).to_csv(ROOT/filename,index=False)

@torch.inference_mode()
def replay(cfg,raw):
    path=P/'signed/mixed_source';sys.path.insert(0,str(path));sys.path.insert(1,str(path.parent))
    from field import MixedField
    lib=AugmentedLibrary();heads={};dense={}
    for k in cfg['candidates']:
        parts=k.split('/')
        if parts[0]=='neural' and parts[1]=='mixed' and parts[2] in ('signed','generic','xonly','raw'):
            n=MixedField(parts[2]).cuda().eval();n.load_state_dict(torch.load(path/f'mixed_{parts[2]}_{parts[3]}_1500.pt',map_location='cuda')['weights']);heads[k]=n
    for k,pt in [('weighted12_42','weighted12_multi_42.pt'),('exact12_42','exact12_multi_42.pt')]:
        n=DenseTwelve().cuda().eval();n.load_state_dict(torch.load(ROOT/pt,map_location='cuda')['weights']);dense[k]=n
    rec=[];counter=[]
    for batch,meta in iterdata('replication'):
        x,b,v,y=(batch[k].cuda() for k in ('x','b','v','y'));arr,f,_=lib(x,b,v);h,e,q,s=(arr[:,:,i] for i in (8,9,10,11));ctx=context(arr,f)
        pp={k:n(x,q,h,e,s) for k,n in heads.items()};pp.update({k:n(ctx,arr) for k,n in dense.items()})
        for arm,p in pp.items():
            m=(p-y).square().mean((1,3,4)).tolist()
            for r,z in zip(meta,m):
                rec.extend(dict(domain=r['domain'],file=r['file'],rate=r['rate'],origin=r['origin'],lead=i+1,arm=arm,independent=v) for i,v in enumerate(z))
        a=pp[cfg['primary']];net=heads[cfg['primary']]
        variants={'own':a,'no_q_sameweights':net(x,s,h,e,s),'displaced_q':net(x,s+(q-s).roll(8,-1),h,e,s),
            'inside_twelve':torch.minimum(torch.maximum(a,arr.min(2).values),arr.max(2).values)}
        for tag,p in variants.items():
            for r,vv in zip(meta,(p-y).square().flatten(1).mean(1).tolist()):counter.append(dict(domain=r['domain'],file=r['file'],origin=r['origin'],rate=r['rate'],arm=tag,mse=vv))
    idx=['domain','file','rate','origin','lead','arm'];journal=pd.DataFrame(rec).merge(raw[idx+['unique','mse']],on=idx,validate='one_to_one')
    assert len(journal)==len(rec) and np.allclose(journal.independent,journal.mse,rtol=5e-5,atol=1e-9)
    err=(journal.independent-journal.mse).abs()
    journal.to_csv(ROOT/'second_replay_leads.csv.gz',index=False)
    counter=pd.DataFrame(counter).merge(raw[['domain','file','unique']].drop_duplicates(),on=['domain','file'],validate='many_to_one')
    counter.to_csv(ROOT/'second_counter_windows.csv.gz',index=False)
    counter[counter.unique].groupby(['domain','file','rate','arm']).mse.mean().groupby(['domain','rate','arm']).mean().to_csv(ROOT/'second_counter_summary.csv')
    return dict(independently_replayed_values=len(journal),replay_max_abs=float(err.max()),replay_max_relative=float((err/journal.mse.clip(lower=1e-18)).max()))
if __name__=='__main__':
    device();cfg,raw,band,checks=locked();evaluate(cfg,raw,band);checks.update(replay(cfg,raw))
    (ROOT/'second_independent_receipt.json').write_text(json.dumps(checks,indent=2)+'\n');print(json.dumps(checks,indent=2))
