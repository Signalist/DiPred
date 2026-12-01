"""Rerun production forecasts in a fresh export of a Git commit and compare every released window."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import numpy as np
import pandas as pd

def replay(fixtures,outfile):
    import torch
    from reliability.backbone import configure
    from .data import OUT
    from .predict import predictor
    from .seal import verify
    from .followup import verify as follow,ConditionalHandoff
    configure();verify();follow()
    rows=[]
    for case in json.loads((fixtures/'cases.json').read_text()):
        x=torch.from_numpy(np.load(fixtures/(case['name']+'_x.npy'))).cuda()
        y=torch.from_numpy(np.load(fixtures/(case['name']+'_y.npy'))).cuda()
        if case['kind']=='primary':
            fn=predictor(case['domain'],42,case['profile']);v=fn(x,1200)
            with np.load(OUT/f'trial_{case["tag"]}_{case["domain"]}_42.npz') as a:
                idx=np.flatnonzero((a['files']==case['file'])&(a['start']==case['start']))[0]
                expected=a['values'][idx,list(a['arm']).index(fn.arm),:,0]
        else:
            v,c,take=ConditionalHandoff(42)(x,1200)
            table=pd.read_csv(OUT/f'stopping_eval_{case["tag"]}_42.csv.gz')
            z=table[(table.file==case['file'])&(table.start==case['start'])&(table.arm=='conditional')].sort_values('j')
            assert bool(take.item())==bool(z.long.iloc[0]) and int(c.item())==(20 if take.item() else 4)
            expected=z.mse.to_numpy()
        computed=(v-y).square().mean((1,3,4)).reshape(60,20).mean(1).cpu().numpy()
        peak=float(np.max(np.abs(computed-expected)/np.maximum(expected,1.e-10)))
        if peak>.001:raise AssertionError((case,peak))
        rows.append(dict(**case,max_relative_window_mse_difference=peak))
    outfile.write_text(json.dumps(rows,indent=2)+'\n')

def replay_facility(source, folder, env):
    cwd = source/'Corrector-no-gt'
    study = cwd/'complement'
    scores = study/'results/facility_windows.csv.gz'
    keys = ['case','domain','seed','arm','first']
    def window_scores():
        table = pd.read_csv(scores, dtype={'case': str}).set_index(keys).sort_index()
        if table.index.has_duplicates:
            raise AssertionError('duplicate archived facility windows')
        return table.mse
    expected = window_scores()
    subprocess.run([sys.executable,'-m','complement.facility',str(folder.resolve())],
                   cwd=cwd, env=env, check=True)
    subprocess.run([sys.executable,'-m','complement.facility_report'], cwd=cwd, env=env, check=True)
    actual = window_scores()
    if not actual.index.equals(expected.index):
        raise AssertionError('facility identity or window differs')
    relative = np.abs(actual-expected)/np.maximum(expected,1e-12)
    if not np.isfinite(relative).all() or relative.max() > 0.001:
        raise AssertionError('external rerun exceeds window tolerance')
    return dict(windows=len(actual), forecasts=len(actual.index.droplevel('first').unique()),
                max_relative_window_mse_difference=float(relative.max()))


def check(repo,commit,facility_data=None):
    from .data import OUT,ROOT,cases,read,save
    from .followup import rows
    def git(*args):
        return subprocess.check_output(['git','-C',str(repo),*args])
    full=git('rev-parse',commit).decode().strip();tree=git('ls-tree','-r','--name-only',full).decode().splitlines()
    old=json.loads((ROOT.parent/'conditional_rollout/results/freeze.json').read_text())['assets']
    required={'Corrector-no-gt/'+k for k in old if k not in ('legacy_protocol','legacy_checkpoint')}
    required.update({'Corrector-no-gt/conditional_rollout/results/freeze.json','Corrector-no-gt/conditional_rollout/results/freeze.sha256',
                     'reliability/checkpoints/current.pt','results/residual_dynamics/protocol.json'})
    for s in (7,42,109):required.add(f'Corrector-no-gt/conditional_rollout/results/gate_source_fit_{s}.json')
    required.update(p for p in tree if p.endswith('.py') and (p.startswith(('Corrector-no-gt/','reliability/')) or '/' not in p))
    required={p for p in required if not p.startswith('Corrector-no-gt/complement/')}
    if not required.issubset(tree):raise RuntimeError(required-set(tree))
    with tempfile.TemporaryDirectory(prefix='dipred-corr-export-') as tmp:
        base=Path(tmp);source=base/'repo';source.mkdir();fix=base/'fixtures';fix.mkdir()
        tar=base/'export.tar'
        subprocess.run(['git','-C',str(repo),'archive','--format=tar','-o',str(tar),full,'Corrector-no-gt/complement',*sorted(required)],check=True)
        with tarfile.open(tar) as archive:archive.extractall(source)
        records=[]
        def add(tag,r,domain,profile,kind):
            name=tag+'_'+profile
            for key,offset,n in [('x',0,20),('y',20,1200)]:np.save(fix/(name+'_'+key+'.npy'),read([r],offset,n).cpu().numpy())
            records.append(dict(name=name,tag=tag,file=r['file'],start=r['start'],domain=domain,profile=profile,kind=kind))
        for tag in ('station_middle','paired_sim','forced_test','forced_transfer'):
            d='forced' if tag=='forced_test' else 'station'
            for profile in ('handoff','source_selected'):add(tag,cases(tag)[0],d,profile,'primary')
        for tag in ('fresh_deforming','fresh_driven_sim'):add(tag,rows(tag)[-1],'forced','threshold','supplement')
        (fix/'cases.json').write_text(json.dumps(records))
        env=dict(os.environ);env['DIPRED_SOURCE_ROOT']=str(source);env['PYTHONDONTWRITEBYTECODE']='1'
        previous=env.get('PYTHONPATH','').split(os.pathsep)
        env['PYTHONPATH']=os.pathsep.join([str(source)]+[p for p in previous if p.endswith('/runtime/py38')])
        log=base/'verification.json'
        subprocess.run([sys.executable,'-m','complement.export_check','--fixtures',str(fix),'--out',str(log)],
                       cwd=source/'Corrector-no-gt',env=env,check=True)
        result=json.loads(log.read_text())
        external = replay_facility(source, facility_data, env) if facility_data else None
        save(OUT/'export_check.json',dict(commit=full,facility=external,repo_tree_entries=len(tree),exported_files=sum(p.is_file() for p in source.rglob('*')),dependency_files=len(required),primary_and_followup_manifests_verified=True,
                                          outputs=result,max_relative_window_mse_difference=max(r['max_relative_window_mse_difference'] for r in result)))
        print('clean export',full,len(result),'forecasts',max(r['max_relative_window_mse_difference'] for r in result),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path);p.add_argument('--commit');p.add_argument('--fixtures',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--facility-data',type=Path)
    a=p.parse_args()
    if a.fixtures:replay(a.fixtures,a.out)
    else:check(a.repo,a.commit,a.facility_data)
