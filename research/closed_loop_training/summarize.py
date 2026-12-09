"""File-level aggregation of verified, complete forecasts. Seeds never increase sample size."""
import argparse
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
OLD=HERE.parent/'physical_state/results'
ROLES=['selection','locked12','historical22','cylinder7','extra26']
KEY=['arm','file','start','block','channel']
MET=['mse','dynamic','tail','mean','high_k','high_t','phase','increment','boundary','u','v','short']
A='A-corr-direct-full-n144-h2-allfit'
B='half/late_only'

def family(name):
    return re.sub(r'-s(42|7|109)-','-',re.sub(r'/(42|7|109)$','',name))

def paths(role,p):
    if role=='extra26':
        yield OLD/f'extra-{p}-blocks.csv.gz','old'
        yield OLD/f'extra-legacy-{p}-blocks.csv.gz','old'
    else:
        for k in ('base','ts','cl','delay','common','long'):
            yield OLD/f'{k}-{role}-{p}-blocks.csv.gz','old' if k!='long' else 'long'
    for kind in (['core','follow','cold','affine'] if p=='A' else ['stack']):
        yield OUT/f'{role}-{p}-{kind}-blocks.csv.gz','new'
    if p=='A' and role=='selection':yield OUT/'selection-A-affineab-blocks.csv.gz','new'
    if p=='B':
        for k,tag in [('staggered','half'),('substeps','quarter'),('shared-offset','eight')]:
            yield OUT/f'{k}-{role}-blocks.csv.gz',tag

def audit(d,path,origins):
    assert set(zip(d.file,d.start))==origins
    assert not d.duplicated(KEY).any()
    assert d.groupby('arm').size().eq(18*len(origins)).all()
    assert not d[['mse','dynamic','failed']].isna().any().any()
    assert set(d.block)==set(range(1,10)) and set(d.channel)=={'u','v'}
    q=pd.read_csv(str(path).replace('-blocks.csv','-frames.csv'),usecols=KEY+['frame','mse'])
    assert len(q)==20*len(d) and not q.duplicated(KEY+['frame']).any()
    assert ((q.frame-1)//20+1==q.block).all() and not q.mse.isna().any() and set(q.frame)==set(range(1,181))
    lead=q.groupby(KEY).mse.agg(['mean','size'])
    assert lead['size'].eq(20).all()
    truth=d.set_index(KEY).sort_index().mse
    assert lead.index.equals(truth.index) and np.allclose(lead['mean'],truth,atol=1e-15,rtol=2e-8)
    assert np.allclose(d.mse,d['mean']+d.dynamic,atol=1e-15,rtol=2e-8)
    return dict(table=path.name,origins=len(origins),models=d.arm.nunique(),blocks=len(d),frames=len(q),
                flagged=int(d.failed.sum()),nonfinite=int((~np.isfinite(d.mse)).sum()))

def read(role,p,origins,audits,partial):
    data=[]
    for path,kind in paths(role,p):
        if partial and not path.exists():continue
        d=pd.read_csv(path)
        if kind in ('new','half','quarter','eight'):
            audits.append(audit(d,path,origins))
            if kind!='new':d['arm']=kind+'/'+d.arm
        else:
            assert set(zip(d.file,d.start))==origins
            if kind=='long':d=d[d.arm=='reference'].copy()
            d['arm']='old/'+d.arm
        data.append(d)
    df=pd.concat(data,ignore_index=True)
    assert not df.duplicated(KEY).any()
    for col in ['phase','increment','boundary']:
        if col not in df:df[col]=np.nan
    df['tail']=df.mse.where(df.block>=7)
    df['short']=df.mse.where(df.block==1)
    for chan in 'uv':df[chan]=df.mse.where(df.channel==chan)
    return df

def compare(df,p,role):
    primary=A if p=='A' else B
    anchors=['old/CL-7','old/shared','old/physical','old/direct','old/TS','old/corr','old/reference','old/native','old/simple_s109']
    contrasts=[(primary,k) for k in anchors]
    if p=='A':
        mate=A.replace('-full-','-stop-')
        contrasts.extend([(primary,mate),(mate,mate.replace('-stop-','-offline-')),
            (A.replace('direct','inverse'),A),(A.replace('-allfit','-noaction-allfit'),A),
            (A.replace('direct-full','raw-offline'),A.replace('full','offline')),
            ('A-affine-direct-stop-n48-h2','A-affine-direct-offline-n48-h2'),
            (A,'ref/corr')])
    else:
        contrasts.extend([(k,B) for k in ('half/direct','half/continuation','half/unmeasured','half/scrambled','quarter/stop')])
        contrasts.extend([('eight/offset',anc) for anc in ['old/shared','old/physical','old/CL-7','eight/same_origin']])
        contrasts.extend([('quarter/full','quarter/stop'),('quarter/stop','quarter/fixed')])
    records=[]
    for a,b in contrasts:
        pivot=df.set_index(['arm','file']).sort_index()
        if a not in df.arm.values or b not in df.arm.values:continue
        x=pivot.loc[a];y=pivot.loc[b];assert x.index.equals(y.index)
        ids=np.random.RandomState(4217).randint(len(x),size=(5000,len(x)))
        for k in ('mse','dynamic','tail'):
            u=x[k].values;v=y[k].values
            if np.isfinite(u).all() and np.isfinite(v).all():
                g=100*(1-u.mean()/v.mean());boot=100*(1-u[ids].mean(1)/v[ids].mean(1))
                lo,hi=np.quantile(boot,[.025,.975])
            else:g=lo=hi=np.nan
            records.append([p,role,a,b,k,len(x),g,lo,hi])
    return records

def main(partial=False):
    origins=pd.read_csv(OUT/'origins.csv')
    files=[];audits=[];net=[];contrasts=[];examples=[];onsets=[]
    for p in 'AB':
        for role in ROLES:
            these=origins[origins.role==role]
            d=read(role,p,set(zip(these.file,these.start)),audits,partial)
            # Source and replication cases carry the same number of origins per file within a panel.
            per=d.groupby(['arm','file','start'])[MET].mean()
            per['flagged']=d.groupby(['arm','file','start']).failed.max()
            per['peak']=d.groupby(['arm','file','start']).peak.max()
            single=per.groupby(['arm','file']).mean().reset_index()
            single['role']=role;single['protocol']=p;files.append(single.copy())
            single['arm']=single.arm.map(family)
            averaged=single.groupby(['arm','file'],as_index=False).mean(numeric_only=True)
            panel=averaged.groupby('arm').mean(numeric_only=True).reset_index()
            panel['role']=role;panel['protocol']=p;panel['files']=len(these.file.unique())
            net.append(panel);contrasts.extend(compare(averaged,p,role))
            # Earliest relative deterioration on each actual origin, including never.
            primary=A if p=='A' else B;d['family']=d.arm.map(family)
            comp=['ref/corr','old/CL-7'] if p=='A' else ['old/CL-7']
            for anchor in comp:
                v=d[d.family.isin([primary,anchor])].groupby(['family','file','start','block']).mse.mean().unstack('family')
                if primary not in v or anchor not in v:continue
                for (file,start),g in v.groupby(level=['file','start']):
                    bad=g[g[primary]>g[anchor]]
                    onsets.append([p,role,primary,anchor,file,start,int(bad.index[0][-1]) if len(bad) else 0])
            if role in ('locked12','cylinder7','extra26'):
                file=sorted(these.file.unique())[0];start=these[these.file==file].start.min()
                sub=d[(d.file==file)&(d.start==start)&d.family.isin([primary,'old/CL-7','old/shared','old/physical'])]
                rec=sub.groupby(['family','block'])[['mse','dynamic','failed']].mean().reset_index()
                rec['role']=role;rec['protocol']=p;rec['file']=file;rec['start']=start;examples.append(rec)
    suffix='-partial' if partial else ''
    tables={'panel-scores':pd.concat(net),'file-seed-scores':pd.concat(files),'score-audit':pd.DataFrame(audits),
            'contrasts':pd.DataFrame(contrasts,columns=['protocol','role','candidate','reference','metric','files','gain_pct','lo95','hi95']),
            'examples':pd.concat(examples),'first-degradation':pd.DataFrame(onsets,columns=['protocol','role','arm','reference','file','start','first_block'])}
    for name,table in tables.items():
        ext='.csv.gz' if name in ('file-seed-scores','first-degradation') else '.csv'
        table.to_csv(OUT/(name+suffix+ext),index=False,float_format='%.10g')
    ledger=[]
    for path in sorted(OUT.glob('[AB]-*.json')):
        v=json.loads(path.read_text())
        if 'name' not in v:continue
        ledger.append(dict(run=v['name'],files=len(v['source_indices']),updates=v['steps'],targets=v['targets'],
            training_native_samples=v['training_native_samples'],offline_tape_native_samples=v['cache_native_samples'] if v['regime']=='offline' else 0,
            seconds=v['training_seconds'],peak_MiB=v['peak_MiB'],**{k:v['curves'][-1][k] for k in ['mse','dynamic','tail']}))
    pd.DataFrame(ledger).to_csv(OUT/('ledger'+suffix+'.csv'),index=False,float_format='%.10g')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true')
    main(ap.parse_args().partial)
