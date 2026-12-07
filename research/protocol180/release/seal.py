"""Seal actual candidates, their controls, weights and historical evidence, then allow outer scoring."""
import json
import shutil
import subprocess
from pathlib import Path
import pandas as pd
from ..train import *
from ..release.outer import install

RES=HERE/'results'
def copy_weight(path):
    name=digest(path)+'.pt';dest=RES/'checkpoints'/name
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():shutil.copyfile(path,dest)
    assert digest(dest)==name[:-3]
    return name

def gather(task):
    ref=load(PROTOCOL/(task+'-reference.json'));base=CACHE/'baselines'/task
    source=CACHE/'controller'/task;dest=RES/'controller'/task
    shutil.copytree(source,dest,dirs_exist_ok=True)
    events=[json.loads(s) for s in (source/'events.jsonl').read_text().splitlines()]
    logbook=[];arms={};trials={};eligible=[];selected=ref['reference']
    for name,cfg in ref['configs'].items():
        arm=dict(config=cfg,checkpoints={})
        for seed in SEEDS:
            f=base/name/str(seed)
            arm['checkpoints'][str(seed)]=copy_weight(f/'model.pt')
            log=RES/'fits'/task/name/str(seed);log.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(f/'fit.json',log/'fit.json')
        arms[name]=arm
    for e in events:
        if e['event'] not in ('baseline','iteration'):continue
        l=load(source/e['verify_log']);record=dict(outcome=e.get('outcome',e['event']),guard=e.get('guard'),
              candidate=e.get('trial_commit',e['head']),verify=l['command'],seconds=l['duration_seconds'],returncode=l['returncode'])
        record['parent']=git('rev-parse',record['candidate']+'^')
        logbook.append(record)
        if l['returncode']!=0:continue
        m=json.loads(l['stdout'].strip().splitlines()[-1]);record['measurement']=m
        if e['event']=='baseline':continue
        name=m['spec']['hypothesis'];f=Path(m['path']);cfg=m['spec']['config']
        row=dict(config=cfg,checkpoints={})
        attempt=RES/'attempts'/task/name
        attempt.mkdir(parents=True,exist_ok=True)
        if cfg.get('custom'):
            code=attempt/'model.py'
            code.write_bytes(subprocess.check_output(['git','show',record['candidate']+':research/protocol180/candidates/'+task+'/model.py']))
            row.update(code=str(code.relative_to(HERE)),code_sha=digest(code))
        for seed in SEEDS:
            loc=f/str(seed);row['checkpoints'][str(seed)]=copy_weight(loc/'model.pt')
            z=attempt/str(seed);z.mkdir(exist_ok=True)
            for n in ('fit.json','measurement.json'):shutil.copyfile(loc/n,z/n)
            for n in ('receipts.csv.gz','leads.npz','cost.json','windows.csv.gz'):shutil.copyfile(loc/'dev'/n,z/n)
        trials[name]=(row,m)
        if e['outcome']=='keep':selected=name
        eligible.append((m['J'],name))
    assert eligible
    examined=selected if selected in trials else min(eligible)[1]
    # Frozen mechanism controls. Ineligible trials can serve as explicitly identified diagnostics.
    for name,(row,m) in trials.items():arms[name]=row
    target=arms[examined]
    if task=='A':
        for name,over in [('route_closed',dict(writeback=True)),('route_open',dict(writeback=False)),
                          ('skip_fifth_closed',dict(writeback=True,skip=4))]:
            arms[name]=dict(target,**over)
    spatial = next((row for row, _ in trials.values() if row['config'].get('custom')), None)
    if target['config'].get('custom'):
        spatial = target
    if spatial:
        install(task,spatial)
        cfg=dict(spatial['config'],space='point')
        control=dict(spatial,config=cfg,checkpoints={})
        for seed in SEEDS:
            loc=CACHE/'controls'/task/'point'/str(seed)
            fit(task,cfg,seed,loc,ref['normalizers'])
            control['checkpoints'][str(seed)]=copy_weight(loc/'model.pt')
            log=RES/'fits'/task/'point'/str(seed);log.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(loc/'fit.json',log/'fit.json')
        arms['point_same_size']=control
        if cfg.get('adapt'):
            arms['point_same_size-frozen']=dict(control,config=dict(cfg,adapt=False))
    if task=='B':
        for name,(row,_) in trials.items():
            if row['config'].get('adapt'):
                arms[name+'-frozen']=dict(row,config=dict(row['config'],adapt=False))
    simple=min((n for n in ref['configs'] if n.startswith('simple')),key=ref['ranking'].get)
    save(RES/'controller'/task/'ledger.json',logbook)
    return dict(reference=ref['reference'],primary=selected,examined=examined,simple=simple,arms=arms,
                scope='three primary domains; airfoil extra stress; all models sealed before outer labels')
if __name__=='__main__':
    result={task:gather(task) for task in ('A','B')}
    save(RES/'outer-lock.json',result)
