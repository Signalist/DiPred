"""Bounded agent-driven Git experiment loop. All failures have NA scores."""
import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path
from datetime import datetime,timezone
from registry import ROOT,read,save,sha
from data import verify_objects

def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT).decode().strip()

def freeze():
    files=[*sorted((ROOT/'frozen_eval').glob('*.py')),ROOT/'frozen_eval/splits.json',
           *[ROOT/n for n in ['SOURCES.lock.json','baseline_manifest.json','RESEARCH_CHARTER.md','env.sh',
             'budget.json','hypotheses.jsonl','program.md','loop.py']]]
    save(ROOT/'frozen.json',{str(p.relative_to(ROOT)):sha(p) for p in files})

def verify(roles):
    frozen=read(ROOT/'frozen.json')
    for k,h in frozen.items():assert sha(ROOT/k)==h,k
    deps=read(ROOT/'baseline_manifest.json')
    for k,h in {**deps['sources'],**deps['weights']}.items():assert sha(Path(os.environ['DIPRED_TS_ROOT'])/k)==h,k
    for role in roles:
        idx=ROOT/'frozen_eval'/('data_'+role+'.json')
        expected=git('show','HEAD:'+git('rev-parse','--show-prefix')+str(idx.relative_to(ROOT)))
        assert json.loads(expected)==read(idx)
    verify_objects(roles)
    return dict(freeze=sha(ROOT/'frozen.json'),data={s:sha(ROOT/'frozen_eval'/('data_'+s+'.json')) for s in roles},weights=sha(ROOT/'baseline_manifest.json'))

def append(path,row):
    with path.open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')

def run(a):
    out=ROOT/'runs'/a.id
    out.mkdir(parents=True,exist_ok=False)
    roles=['validation'] if a.arm=='baseline' else ['fit','validation']
    cap=read(ROOT/'budget.json')
    ledger=ROOT/'results.tsv'
    n=len(ledger.read_text().splitlines())-1 if ledger.exists() else 0
    assert n<cap['max_screen']
    commit=git('rev-parse','HEAD')
    code=[ROOT/'train.py',*sorted((ROOT/'models').glob('*.py'))]
    for p in code:
        k=str(p.relative_to(ROOT))
        assert git('hash-object',k)==git('rev-parse','HEAD:'+git('rev-parse','--show-prefix')+k)
    if a.parent!='root':
        parent=read(ROOT/'runs'/a.parent/'receipt.json')
        changed=git('diff','--name-only',parent['commit'],commit,'--','train.py','models','frozen_eval','loop.py')
        # Compare scientific source to the frozen manifest; a newly sealed
        # partition receipt is an output, and has its own Git/hash check.
        editable=[s for s in changed.splitlines() if '/models/' not in s and
                  not s.endswith(('/train.py','/loop.py')) and
                  Path(s).name not in {'data_fit.json','data_validation.json'}]
        if editable:raise ValueError(editable)
    cmd=[sys.executable,'train.py']
    env=dict(os.environ,RUN_DIR=str(out),ARM=a.arm)
    fact=dict(experiment_id=a.id,hypothesis_id=a.hypothesis,parent=a.parent,commit=commit,
        time_utc=datetime.now(timezone.utc).isoformat(),command=cmd,env=dict(ARM=a.arm,RUN_DIR=str(out)),
        host=platform.node(),controls=a.controls,change=a.change,roles=roles,budget_seconds=cap['wall_screen_seconds'],
        point_rows='runs/'+a.id+'/point.csv.gz',raw_log='runs/'+a.id+'/run.log')
    start=time.monotonic()
    try:
        fact['before']=verify(roles)
        with (out/'run.log').open('w') as log:
            proc=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,timeout=fact['budget_seconds'])
        if proc.returncode:raise RuntimeError('training exit '+str(proc.returncode))
        metrics=read(out/'summary.json')
        assert float('-inf')<metrics['mse']<float('inf')
        fact.update(metrics=metrics,status='measured')
    except Exception:
        fact.update(status='crash',error=traceback.format_exc(),metrics={'mse':None})
    try:fact['after']=verify(roles)
    except Exception:fact.update(status='crash',freeze_failure=traceback.format_exc(),metrics={'mse':None})
    fact['wall_seconds']=time.monotonic()-start
    save(out/'receipt.json',fact)
    append(ROOT/'evidence.jsonl',fact)
    if fact['status']=='crash':decide(a.id,'crash','Execution or verification failed; metric excluded.','Inspect raw failure and repair before comparing.')
    print(a.id,fact['status'],fact['metrics']['mse'])
    if fact['status']=='crash':raise SystemExit(1)

def decide(eid,status,reason,next_action):
    fact=read(ROOT/'runs'/eid/'receipt.json')
    path=ROOT/'results.tsv'
    if path.exists() and any(r['experiment_id']==eid for r in csv.DictReader(path.open(),delimiter='\t')):raise ValueError('duplicate decision')
    row=dict(experiment_id=eid,hypothesis_id=fact['hypothesis_id'],parent=fact['parent'],commit=fact['commit'],
        mse=fact['metrics']['mse'] if fact['metrics']['mse'] is not None else 'NA',wall_seconds=fact['wall_seconds'],status=status,
        reason=reason,next=next_action,receipt='runs/'+eid+'/receipt.json')
    header=not path.exists()
    with path.open('a') as f:
        w=csv.DictWriter(f,row,delimiter='\t'); 
        if header:w.writeheader()
        w.writerow(row)
    append(ROOT/'evidence.jsonl',row)
    with (ROOT/'decisions.md').open('a') as f:f.write(f"\n- **{eid} · {status}** {reason} {next_action}\n")
if __name__=='__main__':
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='op',required=True)
    sub.add_parser('freeze')
    q=sub.add_parser('run')
    for k in ('id','arm','parent','hypothesis','change','controls'):q.add_argument(k)
    q=sub.add_parser('decide')
    for k in ('id','status','reason','next'):q.add_argument(k)
    a=p.parse_args()
    if a.op=='run':run(a)
    elif a.op=='freeze':freeze()
    else:decide(a.id,a.status,a.reason,a.next)
