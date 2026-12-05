"""Compare models first within the same file, then within each prespecified source domain."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from mix import HERE, REV
from issued import bundle
from replay import ALLOWED, METRICS, sha

def factor(tab):
    per=tab.groupby(['track','arm','seed','role','domain','file'])[list(METRICS)].mean()
    tab=per.groupby(level=['track','arm','seed','role','domain']).mean().reset_index()
    keys=['track','role','domain']
    ref=tab[tab.arm=='fforma6'][keys+['mse','dynamic']].rename(columns={'mse':'ff_mse','dynamic':'ff_dynamic'})
    tab=tab.merge(ref,on=keys,validate='many_to_one')
    tab['ratio_ff']=tab.mse/tab.ff_mse;tab['dynamic_ratio_ff']=tab.dynamic/tab.ff_dynamic
    tab['fluctuation_rms_ratio']=np.sqrt(tab.prediction_wave/tab.true_wave)
    tab['fluctuation_corr']=tab.cross_wave/np.sqrt(tab.prediction_wave*tab.true_wave)
    return per.reset_index(),tab

def score(tab):
    roles=tab.groupby(['track','arm','seed','role']).ratio_ff.mean().reset_index()
    parts=[]
    for label,include in [('original_two',ALLOWED[:2]),('all_three',ALLOWED)]:
        data=roles[roles.role.isin(include)].copy();data['criterion']=np.log(data.ratio_ff)
        data=data.groupby(['track','arm','seed']).criterion.mean().reset_index()
        data['scope']=label;parts.append(data)
    return pd.concat(parts,ignore_index=True)

def contrasts(per):
    rows=[]
    cols=['file','domain','role']
    for track,data in per.groupby('track'):
        for sp in (42,7,109):
            primary=data[(data.arm=='signed')&(data.seed==sp)]
            if primary.empty:continue
            for name,other in data.groupby('arm'):
                if name=='signed':continue
                dst=sp if sp in other.seed.unique() else int(other.seed.unique()[0])
                other=other[other.seed==dst]
                j=primary.merge(other,on=cols,suffixes=('_p','_c'),validate='one_to_one')
                for (role,domain),d in j.groupby(['role','domain']):
                    p=d.mse_p.values;c=d.mse_c.values
                    rng=np.random.default_rng(7764);idx=rng.integers(0,len(d),size=(3000,len(d)))
                    boost=lambda a,b:100*(1-a/b)
                    sample=boost(p[idx].mean(1),c[idx].mean(1));ci=np.quantile(sample,[.025,.975])
                    rows.append(dict(track=track,signed_seed=sp,competitor=name,other_seed=dst,role=role,domain=domain,
                                     n_files=len(d),wins=int((p<c).sum()),mse_signed=p.mean(),mse_comp=c.mean(),
                                     gain=boost(p.mean(),c.mean()),low=ci[0],high=ci[1],
                                     dyn_gain=boost(d.dynamic_p.mean(),d.dynamic_c.mean()),
                                     mean_field_gain=boost(d.mean_error_p.mean(),d.mean_error_c.mean())))
    return pd.DataFrame(rows)

def breadth():
    src=[];manifest={}
    for role in ('fit','sim_fit','train')+ALLOWED:
        meta=pd.DataFrame(bundle(role)['rows'])
        counts=meta.groupby('domain').agg(n_windows=('file','size'),n_files=('file','nunique'),n_origins=('origin','nunique'))
        counts['n_members']=meta.drop_duplicates(['file','member'] if 'member'in meta else ['file']).groupby('domain').size()
        counts['n_param_groups']=meta.groupby('domain').group.nunique()
        counts['role']=role;src.append(counts.reset_index())
        manifest[role]=sha(REV/(role+'_identity.json'))
    extra=json.load(open(REV/'expanded_ledger.json'))['record']
    df=pd.DataFrame(extra)
    ids=['domain','file','member'];valid={(r['group'],r['file'],r['member']) for r in extra if not r['excluded'] and r['split']=='valid'}
    fit={(r['group'],r['file'],r['member']) for r in extra if not r['excluded'] and r['split']=='train'}
    assert not (fit & valid)
    clean=df[~df.excluded]
    assert clean.velocity.nunique()==len(clean)
    contact={'extra_plan_sha':sha(REV/'expanded_plan.json'),'extra_ledger_sha':sha(REV/'expanded_ledger.json'),
             'issued_identity_sha':manifest,'extra_accepted':len(clean),'extra_excluded':int(df.excluded.sum()),
             'extra_valid_train_shared_group_file_member':len(fit & valid),
             'extra_valid_train_shared_group_file':len({a[:2] for a in fit}&{a[:2] for a in valid}),
             'extra_unique_full_velocity_hashes':int(clean.velocity.nunique())}
    (HERE/'source_identity.json').write_text(json.dumps(contact,indent=2)+'\n')
    pd.concat(src).to_csv(HERE/'source_coverage.csv',index=False)

def observer_results():
    acc=[]
    for tr in ('wake','expanded'):
        d=pd.read_csv(REV/f'reverse_{tr}_validation.csv')
        t=d.groupby(['role','domain','file'])[['mse','persistence']].mean().groupby(['role','domain']).mean().reset_index()
        t['gain']=100*(1-t.mse/t.persistence);t['track']=tr;acc.append(t)
    pd.concat(acc).to_csv(HERE/'observer_inverse_only.csv',index=False)

if __name__=='__main__':
    d=pd.concat([pd.read_csv(HERE/f'{r}_replay_windows.csv.gz') for r in ('expanded','wake')])
    per,domains=factor(d);per.to_csv(HERE/'source_file_means.csv.gz',index=False)
    domains.to_csv(HERE/'source_domain_means.csv',index=False);score(domains).to_csv(HERE/'source_criteria.csv',index=False)
    contrasts(per).to_csv(HERE/'source_paired.csv.gz',index=False)
    observer_results();breadth()
