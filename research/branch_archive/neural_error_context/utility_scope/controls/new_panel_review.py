"""Independent review of score files produced after the frozen new-panel registration."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from seven_bank import HERE
from state_data import file_hash,digest
from history import experts

SCOPE=HERE.parent
BASE=['mse','mean_field','dynamic','lag1','lag4','fluctuation','target_fluctuation','fluct_corr','dot','energy']
KEY=['group','file','member','origin','rate']
REFS=['matched_affine_1200','matched_affine_2400','ordinary_affine_42','B','T','Q','X','history_42','empirical','increment_ar','last','fforma6','stack6','synapse6','exact12_42','seven_spatial','seven_band','blend_42','power_42','raw_action_42','native','simple','strong']
CANDS=['field_42','field_7_1200','field_109_1200','field_42_2400','A','B','Q','native']

def calc(df,key):
    if not key:return df.groupby('arm')[BASE].mean().reset_index()
    return df.groupby([*key,'arm'])[BASE].mean().reset_index()

def summarize(panel):
    point=SCOPE/f'{panel}_point.csv.gz';law=SCOPE/f'{panel}_probability.csv.gz'
    df=pd.read_csv(point);l=pd.read_csv(law)
    key=[k for k in KEY if k in df.columns]
    grp=[k for k in key if k in ['group','file']]
    assert not df.duplicated([*key,'arm','lead']).any() and set(df.lead)==set(range(1,21))
    assert df.groupby([*key,'arm']).lead.nunique().eq(20).all()
    window_counts=df.groupby(key).arm.nunique();assert window_counts.min()==window_counts.max()
    cases=calc(df,key)
    decomp=(cases.mse-cases.mean_field-cases.dynamic).abs()
    assert decomp.max()<3e-8,decomp.max()
    cases.to_csv(HERE/f'{panel}_review_cases.csv.gz',index=False)
    pairs=[];absvals=[];bygroup=[]
    for label,col in [('total',[]),('Re',['group']),('origin',['origin']),('Re_origin',['group','origin'])]:
        cols=[k for k in col if k in key]
        if col!=cols:continue
        units=calc(cases,list(dict.fromkeys(grp+cols)))
        groups=units.groupby(cols[0] if len(cols)==1 else cols) if cols else [('all',units)]
        for idx,g in groups:
            if not isinstance(idx,tuple):idx=(idx,)
            a=calc(g,[]).set_index('arm');ns=g.file.nunique()
            context=dict(scope=label,group='all',origin='all',files=ns);context.update(dict(zip(cols,idx)))
            for arm,row in a.iterrows():absvals.append(dict(**context,arm=arm,**row.to_dict()))
            for cand in CANDS:
                if cand not in a.index:continue
                for r in REFS:
                    if r not in a.index or r==cand:continue
                    t,b=a.loc[cand],a.loc[r];ex=t.mse-b.mse
                    gtotal=lambda m:100*(1-t[m]/b[m]) if b[m] else float('nan')
                    pairs.append(dict(**context,candidate=cand,reference=r,candidate_mse=t.mse,reference_mse=b.mse,gain=gtotal('mse'),dynamic_gain=gtotal('dynamic'),lag1_gain=gtotal('lag1'),lag4_gain=gtotal('lag4'),excess=ex,mean_excess=t.mean_field-b.mean_field,dynamic_excess=t.dynamic-b.dynamic,mean_share=(t.mean_field-b.mean_field)/ex if ex else np.nan))
    pd.DataFrame(absvals).to_csv(HERE/f'{panel}_review_absolute.csv',index=False)
    pd.DataFrame(pairs).to_csv(HERE/f'{panel}_review_contrasts.csv.gz',index=False)
    # All fixed 32-member query laws have the same truth, one prediction per query/window.
    key_l=[k for k in KEY if k in l.columns]
    assert (l.members==32).all() and l.groupby(key_l+['query']).truth.nunique().max()==1
    assert l.groupby(key_l+['arm'])['query'].nunique().eq(6).all()
    assert np.allclose(l.cov90,((l.truth>=l.q05)&(l.truth<=l.q95)).astype(float))
    metrics=['crps','normalized_crps','pin95','width90','cov90']
    outcome=[]
    for c in [[],['query'],['group','origin'],['group','origin','query']]:
        c=[k for k in c if k in l.columns]
        f=l.groupby(list(dict.fromkeys(grp+c+['arm'])))[metrics].mean().groupby(c+['arm']).mean().reset_index();f['aggregation']='+'.join(c) or 'total';outcome.append(f)
    pd.concat(outcome,ignore_index=True).to_csv(HERE/f'{panel}_review_probability.csv',index=False)
    ids=dict(scores_sha=file_hash(point),probability_sha=file_hash(law),rows=len(df),arms=df.arm.nunique(),files=df.file.nunique(),windows=len(window_counts),probability_rows=len(l),law_arms=l.arm.nunique(),physical_decomposition_error=decomp.max())
    return ids

def audit_well_data():
    base=Path(os.environ.get('DIPRED_UTILITY_SCOPE_CACHE','/tmp/dipred-utility-scope-cohorts'))
    reservation=json.loads((SCOPE/'cohorts/well_reservation.json').read_text())['panels']
    rows=[];identity=[];cells=[]
    for ph in ('confirmation','replication'):
        panel='well_'+ph;score=pd.read_csv(SCOPE/f'{panel}_point.csv.gz')
        for idx,r in enumerate(reservation[ph]):
            d=base/panel;meta=json.loads((d/f'{idx:03d}.json').read_text());pt=d/f'{idx:03d}.pt'
            assert file_hash(pt)==meta['cache_sha']
            raw=torch.load(pt,map_location='cpu');x,y=raw['x'],raw['y']
            assert digest(x)==meta['x_sha'] and digest(y)==meta['y_sha']
            assert int(meta['denoises'])==4*len(x) and int(meta['native_forecasts'])==len(x)
            ex=experts(x)
            ps={'native':raw['b'],'strong':raw['v'],'simple':raw['simple'],'last':ex[:,:,1],'increment_ar':ex[:,:,4]}
            f=score[score.file==r['file']]
            for j,o in enumerate(r['origins']):
                h=digest(torch.cat([x[j],y[j]],1))
                identity.append(dict(phase=ph,file=r['file'],Re=r['Re'],member=r['member'],origin=o,x_sha=digest(x[j]),y_sha=digest(y[j]),xy_sha=h,cache_sha=meta['cache_sha']))
                cells.append((ph,r['file'],o,torch.cat([x[j],y[j]],1).flatten(),h))
                for n,v in ps.items():
                    leads=(v-y).square().mean((1,3,4))[j].numpy()
                    recorded=f[(f.arm==n)&(f.origin==o)].sort_values('lead').mse.to_numpy()
                    rows.append(dict(phase=ph,file=r['file'],member=r['member'],origin=o,model=n,max_lead_error=float(np.max(np.abs(leads-recorded)))))
    ident=pd.DataFrame(identity)
    ident.to_csv(HERE/'well_window_identity.csv',index=False)
    rec=pd.DataFrame(rows);rec.to_csv(HERE/'well_raw_recomputed.csv',index=False)
    assert rec.max_lead_error.max()<5e-7,rec.max_lead_error.max()
    pairs=[]
    for i,(ph,f,o,a,ha) in enumerate(cells):
        for ph2,g,og,b,hb in cells[:i]:
            pairs.append(dict(phase=ph,file=f,origin=o,other_phase=ph2,other_file=g,other_origin=og,byte_identical=ha==hb,relative_rms=(a-b).square().mean().sqrt().item()/((a.square().mean()+b.square().mean())*.5).sqrt().item()))
    pd.DataFrame(pairs).to_csv(HERE/'well_field_distances.csv',index=False)
    return dict(identified_windows=len(ident),unique_field_windows=ident.xy_sha.nunique(),unique_histories=ident.x_sha.nunique(),unique_targets=ident.y_sha.nunique(),max_raw_lead_error=rec.max_lead_error.max())

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('panels',nargs='+',choices=['well_confirmation','well_replication','seoul']);o=ap.parse_args()
    torch.set_num_threads(1)
    result={p:summarize(p) for p in o.panels}
    if 'well_confirmation' in o.panels:result['well_raw_fields']=audit_well_data()
    (HERE/('new_panel_review_'+o.panels[0]+'.json')).write_text(json.dumps(result,indent=2)+'\n')
