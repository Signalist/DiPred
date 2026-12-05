"""Summarize domain-excluded transfer, original measured Re, and paired sign reversals."""
import json
import hashlib
from pathlib import Path
import scipy
import numpy as np
import pandas as pd
from extract import HERE,FIT,VAL,DEV,PAIRS,REV
from crossfit import scored,stress,weights

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def do():
    identities={r:pd.read_pickle(HERE/f'{r}_observables.pkl.gz').query("pair=='band' and sign==1") for r in FIT+VAL+DEV}
    info=[];obs=[]
    for r,d in identities.items():
        info.append(dict(role=r,windows=len(d),files=d.groupby(['domain','file']).ngroups,domains=d.domain.nunique(),identity=digest(REV/(r+'_identity.json'))))
        t=d.copy();obs.append(t.assign(role=r))
    meta=pd.concat(obs)
    for fit,val in zip(FIT,VAL):
        def ids(r):return set(zip(identities[r].domain,identities[r].file))
        assert not ids(fit)&ids(val)
    models=['reverse_expanded.pt','expanded_signed_42_1200.pt','expanded_history_42_1200.pt']
    tab={'models':{p:digest(REV/p) for p in models},'source_roles':info,'forbidden_files_loaded': [],
         'shared_fit_validation_domain_file_per_role':0,'source_group_overlap':{}}
    for r,s in zip(FIT,VAL):
        for domain,a in identities[r].groupby('domain'):
            b=identities[s].query("domain==@domain")
            tab['source_group_overlap'][domain]=len(set(a.group.astype(str))&set(b.group.astype(str)))
    (HERE/'audit.json').write_text(json.dumps(tab,indent=2)+'\n')
    all_scores=[];pairs=[];conds=[];inter=[];tally=[]
    for p in PAIRS:
        raw=pd.read_pickle(HERE/f'{p}_predictions.pkl.gz')
        s=pd.read_csv(HERE/f'{p}_scores.csv.gz');f=pd.read_csv(HERE/f'{p}_files.csv.gz');st=pd.read_csv(HERE/f'{p}_stress.csv.gz')
        s['fold']=np.where(s.excluded=='ALL','source_file_heldout','domain_heldout')
        all_scores.append(s)
        choose=raw.query("training=='clean' and excluded=='ALL' and readout=='ridge' and inputs=='constant' and sign==1").copy()
        for (role,domain),a in choose.groupby(['role','domain']):
            t=a.groupby('file')[['u','hmse','nmse','en','var','align']].mean()
            tally.append(dict(pair=p,role=role,domain=domain,files=len(t),windows=len(a),beneficial=int((a.u>0).sum()),
                              mse_history=t.hmse.mean(),mse_native=t.nmse.mean(),mean_energy=t.en.mean(),mean_alignment=t['align'].mean(),
                              always_native_gain=100*(1-t.nmse.mean()/t.hmse.mean())))
        # Compare signed against the exact same held file for each competing information set.
        for (training,ex,sg,role,domain,reg),a in f.groupby(['training','excluded','sign','role','domain','readout']):
            cur=a[a.inputs=='signed'];rng=np.random.default_rng(22851)
            for other in ('activity','power','raw','backpower','constant'):
                c=a[a.inputs==other]
                if c.empty or cur.empty:continue
                j=cur.merge(c,on='file',validate='one_to_one');x=j.routed_x.to_numpy();y=j.routed_y.to_numpy()
                ids=rng.integers(0,len(x),size=(3000,len(x)));physical=100*(1-x.mean()/y.mean())
                draws=100*(1-x[ids].mean(1)/y[ids].mean(1));lo,hi=np.quantile(draws,[.025,.975]) if len(x)>1 else (np.nan,np.nan)
                pairs.append(dict(pair=p,training=training,excluded=ex,sign=sg,role=role,domain=domain,readout=reg,control=other,
                                  files=len(x),wins=int((x<y).sum()),physical_gain=physical,low=lo,high=hi,
                                  dynamic_gain=100*(1-j.rdyn_x.mean()/j.rdyn_y.mean())))
        # Condition grouping for the source measured facility and for the old Seoul measurement.
        true=raw[raw.role.isin(['source_selection','seoul'])].copy()
        true['condition']=true.group.astype(str)
        for cond,t in true.groupby('condition'):
            z,_=scored(t);conds.append(z.assign(condition=cond))
        # A sub-ppm difference in an issued field under floating-point reflection cannot support rank order.
        for (tr,n,reg),q in raw.groupby(['training','inputs','readout']):
            if p!='band' or tr!='reflected_training' or reg!='ridge' or n not in ('signed','activity','power','backpower','raw'):continue
            sub=q[q.excluded!='ALL'];ks=['role','domain','file','member','origin','rate','excluded']
            j=sub[sub.sign==1].merge(sub[sub.sign==-1],on=ks,validate='one_to_one',suffixes=('_p','_m'))
            j=j[(j.u_p>0)!=(j.u_m>0)].copy()
            margin=j.score_p-j.score_m;scale=(j.score_p.abs()+j.score_m.abs()+1)*1e-6
            j['order']=np.where(margin.abs()<scale,.5,(margin*(j.u_p-j.u_m)>0).astype(float))
            j['both']=((j.score_p>0)==(j.u_p>0))&((j.score_m>0)==(j.u_m>0))
            j['relative_energy_difference']=(j.en_p-j.en_m).abs()/j.en_p.clip(lower=1e-12)
            z=j.groupby(['domain','file'])[['order','both','relative_energy_difference']].mean().groupby('domain').mean().reset_index()
            z['files']=j.groupby('domain').file.nunique().reindex(z.domain).values;z['pairs']=j.groupby('domain').size().reindex(z.domain).values
            inter.append(z.assign(inputs=n))
    d=pd.concat(all_scores)
    d=d[d.role.isin(VAL)].groupby(['pair','fold','training','readout','inputs','sign'])[['balanced_accuracy','auc','abserr','energyerr','gain_history','gain_native','dyn_history','dyn_native']].mean().reset_index()
    d.to_csv(HERE/'source_macro.csv',index=False);pd.DataFrame(tally).to_csv(HERE/'prevalence.csv',index=False)
    pd.DataFrame(pairs).to_csv(HERE/'paired_effects.csv.gz',index=False);pd.concat(conds).to_csv(HERE/'measured_conditions.csv.gz',index=False)
    pd.concat(inter).to_csv(HERE/'polarity_intervention.csv',index=False)
if __name__=='__main__':do()
