"""Independent first-confirmation review. The second registration is not accessible here."""
import hashlib,json,sys
import numpy as np
import pandas as pd
import torch
from combine_data import ROOT,device,file_hash
from combine_audit import compare
from weighted_twelve import DenseTwelve
from dense_combine import context
from bank_twelve import AugmentedLibrary
from dataset_v5 import iterdata
P=ROOT.parent
ROLE='confirmation'

def read():
    assert (P/'confirmation_absolute.csv').is_file(),'Wait for the official completed first report'
    cfg=json.loads((P/'freeze_confirmation.json').read_text())
    for path,sha in cfg['files'].items():
        assert file_hash(P/path)==sha,path
    official=pd.read_csv(P/'unified_confirmation_point.csv.gz')
    lineage=json.loads((P/'confirmation_lineage.json').read_text())['files']
    keys=['domain','file','rate','origin','lead','arm']
    assert not official.duplicated(keys).any()
    assert official.groupby(keys[:4]+['arm']).lead.nunique().min()==20
    raw=official.merge(pd.DataFrame(lineage)[['domain','file','unique']],on=['domain','file'],validate='many_to_one')
    absolute=pd.read_csv(P/'confirmation_absolute.csv')
    fs=raw.groupby(['unique','domain','rate','file','arm']).mse.mean().reset_index()
    checks={}
    for scope,part in [('registered',fs),('unique',fs[fs.unique])]:
        own=part.groupby(['domain','file','arm']).mse.mean().groupby(['domain','arm']).mean().rename('ind')
        pub=absolute[absolute.scope==scope].set_index(['domain','arm']).mse.rename('pub')
        both=pd.concat([own,pub],axis=1,join='inner')
        checks[scope+'_fair_aggregation_maxabs']=float((both.ind-both.pub).abs().max())
        assert np.allclose(both.ind,both.pub,rtol=1e-9,atol=1e-12)
    assert set(raw[raw.unique].file).issubset(set(raw.file))
    c=raw.drop_duplicates(['domain','file','rate'])
    assert (c.groupby(['domain','file']).rate.nunique()==2).all()
    checks['registered_files']=int(c[['domain','file']].drop_duplicates().shape[0]);checks['unique_files']=int(c[c.unique][['domain','file']].drop_duplicates().shape[0])
    checks['unique_by_domain']=c[c.unique].groupby('domain').file.nunique().to_dict()
    checks['frozen_identities_verified']=len(cfg['files'])
    return cfg,raw,checks

def comparisons(cfg,raw):
    main=cfg['primary'];data=raw[raw.unique].copy()
    out=[];cad=[]
    base=['BIV','H','empirical','spectral_history','exact12_42','weighted12_42','stack12','fforma12','scalar_full','dense_multi',
          *[c for c in cfg['candidates'] if c.startswith('neural/mixed')]]
    for dom,subset in data.groupby('domain'):
        for rate,f in [(0,subset),*list(subset.groupby('rate'))]:
            for metric in ('mse','mean_field','dynamic','lag1','lag4'):
                tbl=f.groupby(['file','arm'])[metric].mean().unstack()
                for ref in base:
                    if ref in tbl and ref!=main:
                        vals=compare(tbl[main].values,tbl[ref].values,np.random.default_rng(25155))
                        vals['gain_percent']=vals.pop('rate')
                        out.append(dict(domain=dom,rate=rate,metric=metric,reference=ref,**vals))
    for dom,f in data.groupby('domain'):
        ff=f.groupby(['file','rate','arm']).mse.mean().unstack()
        native_use=(ff.BIV<ff.spectral_history).unstack()
        for ref in base:
            if ref in ff and ref!=main:
                score=1-ff[main]/ff[ref];u=score.unstack()
                cad.append(dict(domain=dom,reference=ref,files=len(u),reference_opportunity_switch=int((native_use[1]!=native_use[2]).sum()),wins_rate1=int((u[1]>0).sum()),wins_rate2=int((u[2]>0).sum()),median_within_file_rate_change_percent=100*(u[2]-u[1]).median()))
    pd.DataFrame(out).to_csv(ROOT/'first_review_pairs.csv',index=False);pd.DataFrame(cad).to_csv(ROOT/'first_review_cadence.csv',index=False)

@torch.inference_mode()
def replay(cfg,raw):
    root=P/'signed/mixed_source';sys.path.insert(0,str(root));sys.path.insert(1,str(root.parent))
    from field import MixedField
    lib=AugmentedLibrary()
    dense={}
    for name,w in [('exact12_42','exact12_multi_42.pt'),('weighted12_42','weighted12_multi_42.pt')]:
        n=DenseTwelve().cuda().eval();n.load_state_dict(torch.load(ROOT/w,map_location='cuda')['weights']);dense[name]=n
    group,tag,arm,seed=cfg['primary'].split('/')
    if group!='neural':raise RuntimeError('Independent review code expects a declared neural main')
    net=MixedField(arm).cuda().eval();net.load_state_dict(torch.load(root/f'{tag}_{arm}_{seed}_1500.pt',map_location='cuda')['weights'])
    data=[];inter=[]
    for rr,records in iterdata(ROLE):
        x,b,v,y=(rr[k].cuda() for k in ('x','b','v','y'))
        arr,f,_=lib(x,b,v);ctx=context(arr,f);h,e,q,s=(arr[:,:,i] for i in (8,9,10,11))
        a,c,d,_,_=net(x,q,h,e,s,True)
        fields={cfg['primary']:a,'BIV':q,'spectral_history':s,'native':b,'H':h,'empirical':e,**{k:n(ctx,arr) for k,n in dense.items()}}
        for k,z in fields.items():
            l=(z-y).square().mean((1,3,4)).cpu().numpy()
            for rec,row in zip(records,l):
                data.extend(dict(domain=rec['domain'],file=rec['file'],rate=rec['rate'],origin=rec['origin'],lead=i+1,arm=k,independent=float(val)) for i,val in enumerate(row))
        d=q-s
        cases={'own':a,'own_center':c,'q_replaced_s':net(x,s,h,e,s),'q_displaced':net(x,s+d.roll(8,-1),h,e,s)}
        for name,bank in [('four',arr[:,:,[8,9,10,11]]),('twelve',arr)]:
            low=bank.min(2).values;high=bank.max(2).values
            cases['clamped_'+name]=torch.maximum(torch.minimum(a,high),low)
            cases['oracle_'+name]=torch.maximum(torch.minimum(y,high),low)
        for k,z in cases.items():
            loss=(z-y).square().flatten(1).mean(1);dyn=z-z.mean(2,keepdim=True)-(y-y.mean(2,keepdim=True))
            for rec,m,vv in zip(records,loss.tolist(),dyn.square().flatten(1).mean(1).tolist()):inter.append(dict(domain=rec['domain'],file=rec['file'],origin=rec['origin'],rate=rec['rate'],intervention=k,mse=m,dynamic=vv))
    ind=pd.DataFrame(data);keys=['domain','file','rate','origin','lead','arm']
    scored=ind.merge(raw[keys+['mse','unique']],on=keys,validate='one_to_one')
    assert len(ind)==len(scored)
    gap=(scored.independent-scored.mse).abs()
    assert np.allclose(scored.independent,scored.mse,rtol=4e-5,atol=5e-10)
    scored.assign(abs_difference=gap).to_csv(ROOT/'first_replay_fields.csv.gz',index=False)
    labels=raw[['domain','file','unique']].drop_duplicates()
    inter=pd.DataFrame(inter).merge(labels,on=['domain','file'],validate='many_to_one')
    inter.to_csv(ROOT/'first_counter_windows.csv.gz',index=False)
    ff=inter[inter.unique].groupby(['domain','file','rate','intervention'])[['mse','dynamic']].mean().reset_index()
    out=ff.groupby(['domain','rate','intervention'])[['mse','dynamic']].mean().reset_index()
    out.to_csv(ROOT/'first_counter_summary.csv',index=False)
    return dict(verified_lead_losses=len(scored),maximum_absolute_field_mse_difference=float(gap.max()),maximum_relative_field_mse_difference=float((gap/scored.mse.clip(lower=1e-18)).max()),arms=sorted(scored.arm.unique()))

def probability_scope(raw):
    law=pd.read_csv(P/'unified_confirmation_law.csv.gz')
    labels=raw[['domain','file','unique']].drop_duplicates()
    law=law.merge(labels,on=['domain','file'],validate='many_to_one')
    metrics=['crps','normalized_crps','pin95','cov90','width90']
    table=law[law.unique].groupby(['domain','file','arm','query'])[metrics].mean().groupby(['domain','arm','query']).mean().reset_index()
    table.to_csv(ROOT/'first_unique_probability.csv',index=False)

if __name__=='__main__':
    device();cfg,raw,ck=read();comparisons(cfg,raw);probability_scope(raw);ck.update(replay(cfg,raw));ck['primary']=cfg['primary']
    (ROOT/'first_independent_receipt.json').write_text(json.dumps(ck,indent=2)+'\n');print(json.dumps(ck,indent=2))
