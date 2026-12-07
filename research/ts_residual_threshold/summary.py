"""Matched outcomes conditional on first passage, and unconditional attainment denominators."""
import argparse
import gzip
import numpy as np
import pandas as pd
from .data import ARCHIVE,HERE,OUT,RESULT,ROLES,SEEDS,digest,groups,read,save
from .experiment import run_id


def historical_baseline():
    # Preserve the published numeric strings, including all original columns.
    lines=(OUT/'scores-fixed.csv').read_text().splitlines(keepends=True)
    RESULT.mkdir(exist_ok=True)
    dest=RESULT/'published-simple-residual.csv'
    dest.write_text(lines[0]+''.join(v for v in lines[1:] if v.split(',')[1:3]==['warm','b1']))
    assert len(dest.read_text().splitlines())==1+len(ROLES)
    return dest


def paired(sub,control,rng):
    if sub.empty:
        return dict(files=0,threshold_mse=None,control_mse=None,mean_paired_gain=None,gain_pct=None,lo=None,hi=None)
    fields=sub.groupby('file')[['threshold_mse',control+'_mse']].mean()
    a,b=fields.to_numpy().T
    indices=rng.integers(0,len(a),(5000,len(a)))
    percent=100*(1-a.mean()/b.mean()) if b.mean()>0 else None
    ci=[None,None]
    if len(a)>1 and np.all(b>0):
        ci=np.quantile(100*(1-a[indices].mean(1)/b[indices].mean(1)),[.025,.975]).tolist()
    return dict(files=len(a),threshold_mse=a.mean(),control_mse=b.mean(),mean_paired_gain=(b-a).mean(),
                gain_pct=percent,lo=ci[0],hi=ci[1])


def summarize(eps):
    tag=run_id(eps);out=RESULT/tag
    rng=np.random.default_rng(610501)
    counts=[];comparisons=[];categories=[];b1checks=[];original_checks=[]
    old=pd.read_csv(OUT/'by-seed-fixed.csv').query("period=='warm'").set_index(['role','model','seed'])
    for role in ROLES:
        n=sum((n-1)*len(files) for _,n,files in groups(role))
        for typ,key,mult in [('draws','reached',4),('ensembles','all_four',1)]:
            chunks=[pd.read_csv(out/f'{role}-{s}-{typ}.csv.gz') for s in SEEDS]
            assert all(len(v)==n*mult for v in chunks)
            all_rows=pd.concat(chunks,ignore_index=True)
            keys=['file','window','model_seed']+(['draw'] if mult==4 else [])
            assert not all_rows.duplicated(keys).any()
            for seed,d in [('pooled',all_rows)]+list(all_rows.groupby('model_seed')):
                hit=d[key].astype(bool)
                counts.append(dict(role=role,seed=seed,unit=typ,total=len(d),reached=int(hit.sum()),not_reached=int((~hit).sum()),
                                   rate=hit.mean(),cold_windows_per_seed=sum(len(fs) for _,_,fs in groups(role))))
                for control in ('low','fixed','simple','b1_published'):
                    for scope,s in [('reached',d[hit]),('all',d),('unreached',d[~hit])]:
                        comparisons.append(dict(role=role,seed=seed,unit=typ,scope=scope,control=control,
                                                pairs=len(s),**paired(s,control,rng)))
                    if control in ('low','fixed'):
                        for status,k in d['outcome_'+control].value_counts().items():
                            categories.append(dict(role=role,seed=seed,unit=typ,control=control,outcome=status,count=k))
                lower=(d.threshold_mse<d.low_mse)&(d.threshold_mse<d.fixed_mse)
                for status,mask in [('reached_improved_both',hit&lower),('reached_not_improved_both',hit&~lower),('not_reached',~hit)]:
                    categories.append(dict(role=role,seed=seed,unit=typ,control='both',outcome=status,count=int(mask.sum())))
            if mult==1:
                for s,f in zip(SEEDS,chunks):
                    for name,old_method,target in [('b1_published','b1',b1checks),('fixed','ts4',original_checks)]:
                        measured=f.groupby('file')[name+'_mse'].mean().mean()
                        prior=old.loc[role,old_method,s].mse
                        np.testing.assert_allclose(measured,prior,rtol=2e-6,atol=2e-11)
                        target.append(dict(role=role,seed=s,replay=measured,published=prior))
        dr=all_rows # last table is the four-path ensemble
        individual=pd.concat([pd.read_csv(out/f'{role}-{s}-draws.csv.gz') for s in SEEDS])
        keys=['file','window','model_seed']
        assert dr.set_index(keys).all_four.sort_index().equals(individual.groupby(keys).reached.all().sort_index())
    for name,rows in [('attainment',counts),('paired',comparisons),('outcomes',categories),
                      ('b1-replay',b1checks),('original-replay',original_checks)]:
        pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    # Collect every line-search decision in one portable CSV, indexed by the sealed issue.
    with gzip.open(out/'trace.csv.gz','wt') as fout:
        fout.write('role,model_seed,group,window,file,draw,event,accepted_updates,step,physical_history_mse\n')
        for rp in sorted(out.glob('*-receipts.csv.gz')):
            for row in pd.read_csv(rp).itertuples():
                folder=ARCHIVE/row.folder
                assert digest(folder/'issue.json')==row.issue_sha
                assert digest(folder/'trace.csv.gz')==row.trace_sha
                issue=read(folder/'issue.json')
                with gzip.open(folder/'trace.csv.gz','rt') as fin:
                    next(fin)
                    for line in fin:
                        idx,rest=line.split(',',1);r=issue['rows'][int(idx)]
                        fout.write(f'{row.role},{row.seed},{row.group},{row.window},{r["file"]},{r["draw"]},'+rest)
    historical_baseline()
    print(pd.DataFrame(counts).query("seed=='pooled'").to_string(index=False))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--epsilon',type=float,required=True)
    summarize(ap.parse_args().epsilon)
