"""File-level aggregation of verified, complete forecasts. Seeds never increase sample size."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=Path(os.environ.get('DIPRED_CLOSED_LOOP_OUT',HERE/'results')).resolve()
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
    for kind in (['core','follow','h3','cold','affine'] if p=='A' else ['stack']):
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
    lead=q.groupby(KEY).mse.agg(['mean','max','size'])
    lead.loc[lead['max'].eq(np.inf),'mean']=np.inf
    assert lead['size'].eq(20).all()
    truth=d.set_index(KEY).sort_index().mse
    assert lead.index.equals(truth.index) and np.allclose(lead['mean'],truth,atol=1e-15,rtol=2e-8)
    assert np.allclose(d.mse,d['mean']+d.dynamic,atol=1e-15,rtol=2e-8)
    return dict(table=path.name,origins=len(origins),models=d.arm.nunique(),blocks=len(d),frames=len(q),
                flagged=int(d.failed.sum()),nonfinite=int((~np.isfinite(d.mse)).sum()))

def expected(path,kind,role):
    if kind=='new':
        shard=path.name.split('-')[2]
        lock=json.loads((OUT/f'candidate-lock-{shard}.json').read_text())
        names=set(lock['runs'])
        if role!='selection':names-=set(lock['source_only'])
        if shard in ('core','affine','stack'):names.add('ref/'+{'core':'corr','affine':'affine','stack':'stack'}[shard])
        return names
    seeds=(42,7,109)
    if kind=='half':
        return {'CL-7'} | {f'{a}/{s}' for a in ('late_only','unmeasured','direct','scrambled','continuation') for s in seeds}
    if kind=='quarter':
        return {'CL-7','unit'} | {f'{a}/{s}' for a in ('fixed','stop','full') for s in seeds}
    return {'shared','original'} | {f'{a}/{s}' for a in ('offset','same_origin') for s in seeds}

def read(role,p,origins,audits,partial):
    data=[]
    for path,kind in paths(role,p):
        if partial and not path.exists():continue
        d=pd.read_csv(path)
        audits.append(audit(d,path,origins))
        if kind in ('new','half','quarter','eight'):
            assert set(d.arm)==expected(path,kind,role), path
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
            (A,'ref/corr'),('A-corr-direct-full-n96-h3-allfit',A),('A-corr-direct-full-n96-h3-allfit','A-corr-direct-stop-n96-h3-allfit')])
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

def average(table,keys,columns):
    grouped=table.groupby(keys)[columns]
    means=grouped.mean()
    # pandas may convert an infinity-containing group to NaN. Preserve failures
    # through origin, seed and panel aggregation; missing legacy diagnostics stay blank.
    return means.mask(grouped.max().eq(np.inf),np.inf)

def main(partial=False):
    origins=pd.read_csv(OUT/'origins.csv')
    files=[];audits=[];net=[];contrasts=[];examples=[];onsets=[];replay=[];failcases=[]
    for p in 'AB':
        for role in ROLES:
            these=origins[origins.role==role]
            d=read(role,p,set(zip(these.file,these.start)),audits,partial)
            # Trace every flagged trajectory. The raw A control has a prespecified
            # gain-matched direct counterpart with the same seed and optimizer.
            bad=d.loc[d.failed.ne(0),['arm','file','start']].drop_duplicates()
            for item in bad.itertuples():
                names=[item.arm,item.arm.replace('A-corr-raw-','A-corr-direct-')]
                trace=d[(d.file==item.file)&(d.start==item.start)&d.arm.isin(names)].copy()
                trace['role']=role;trace['protocol']=p;failcases.append(trace)
            pairs=([('ref/corr','old/corr'),('ref/affine','old/reference')] if p=='A' else
                   [('half/CL-7','old/CL-7'),('quarter/CL-7','old/CL-7'),('eight/shared','old/shared'),('ref/stack','old/reference')])
            for a,b in pairs:
                if a not in d.arm.values:continue
                v=d[d.arm.isin([a,b])].pivot(index=KEY[1:],columns='arm',values='mse')
                assert not v.isna().any().any()
                replay.append([role,p,a,b,float((v[a]-v[b]).abs().max())])
            # Source and replication cases carry the same number of origins per file within a panel.
            per=average(d,['arm','file','start'],MET)
            per['flagged']=d.groupby(['arm','file','start']).failed.max()
            per['peak']=d.groupby(['arm','file','start']).peak.max()
            metrics=MET+['flagged','peak']
            single=average(per.reset_index(),['arm','file'],metrics).reset_index()
            single['role']=role;single['protocol']=p;files.append(single.copy())
            single['arm']=single.arm.map(family)
            averaged=average(single,['arm','file'],metrics).reset_index()
            panel=average(averaged,['arm'],metrics).reset_index()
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
    tables={'reference-replay':pd.DataFrame(replay,columns=['role','protocol','replay','archive','max_abs_block_mse_difference']),'panel-scores':pd.concat(net),'file-seed-scores':pd.concat(files),'score-audit':pd.DataFrame(audits),
            'contrasts':pd.DataFrame(contrasts,columns=['protocol','role','candidate','reference','metric','files','gain_pct','lo95','hi95']),
            'examples':pd.concat(examples),'first-degradation':pd.DataFrame(onsets,columns=['protocol','role','arm','reference','file','start','first_block'])}
    tables['failure-cases']=pd.concat(failcases) if failcases else pd.DataFrame(columns=KEY+['role','protocol','mse','peak','failed'])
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
    cost_paths=[OUT/'half-fit-cost.json',OUT/'substeps-lock.json',OUT/'shared-offset-lock.json']
    if not partial:
        weights={}
        for f in sorted(OUT.glob('*.pt')):
            weights[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
        for lock_file in OUT.glob('candidate-lock-*.json'):
            for name,checksum in json.loads(lock_file.read_text())['runs'].items():
                assert weights[name+'.pt']==checksum
        for name,lock_file in [('staggered-B.pt','staggered-lock.json'),('substeps-B.pt','substeps-lock.json'),('shared-offset.pt','shared-offset-lock.json')]:
            assert weights[name]==json.loads((OUT/lock_file).read_text())['sha256']
        (OUT/'weights.sha256').write_text(''.join(f'{digest}  {name}\n' for name,digest in weights.items()))
    if all(f.exists() for f in cost_paths):
        half,quarter,eight=[json.loads(f.read_text()) for f in cost_paths]
        source=pd.concat(files).query("protocol=='B' and role=='selection'").groupby('arm')[['mse','dynamic','tail']].mean()
        for reg in quarter['cost']:
            name='quarter/'+reg['regime']+'/'+str(reg['seed'])
            ledger.append(dict(run=name,files=41,updates=reg['updates'],targets=reg['targets'],
                training_native_samples=reg['native_sample_calls'],seconds=reg['seconds'],peak_MiB=reg['peak_MiB'],
                cost_scope='Per head; shared fixed CL tape excluded',**source.loc[name].to_dict()))
        for tag,head in [('half',half),('eight',eight)]:
            names=[n for n in source.index if n.startswith(tag+'/') and n.split('/')[-1] in ('42','7','109')]
            for i,name in enumerate(names):
                ledger.append(dict(run=name,files=41,updates=1,targets=369,
                    training_native_samples=(head['native_auxiliary_sample_calls'] if tag=='half' else head['native_calls_joint']) if i==0 else None,
                    seconds=head.get('seconds_warm_CL_tape',head.get('seconds')) if i==0 else None,peak_MiB=head['peak_MiB'] if i==0 else None,
                    cost_scope='One closed-form fit; runtime and native queries entered only on first row for all '+tag+' arms and seeds together',
                    **source.loc[name].to_dict()))
    pd.DataFrame(ledger).to_csv(OUT/('ledger'+suffix+'.csv'),index=False,float_format='%.10g')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true')
    main(ap.parse_args().partial)
