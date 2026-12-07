"""Only the task's candidate directory can change in a run."""
import sys
import time
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .engine import *
from ..train import *

def check_lock():
    for n,h in load(PROTOCOL/'freeze.json').items():
        if digest(HERE/n)!=h:raise RuntimeError('frozen protocol changed: '+n)

def destination(task):
    lock=load(PROTOCOL/(task+'-reference.json'))
    key=sha(json.dumps([git('rev-parse','HEAD'),digest(PROTOCOL/'freeze.json'),lock['seeds'],
                         digest(HERE/'candidates'/task/'spec.json'),task]).encode())
    return CACHE/'trials'/task/key

def measurement(task):
    check_lock()
    lock=load(PROTOCOL/(task+'-reference.json'))
    spec=load(HERE/'candidates'/task/'spec.json')
    dst=destination(task)
    rows=[];start=time.perf_counter()
    for seed in SEEDS:
        f=dst/str(seed)
        if spec.get('reference'):
            name=lock['reference'];cfg=lock['configs'][name]
            parent=CACHE/'baselines'/task/name/str(seed)/'model.pt'
            assert digest(parent)==lock['weights'][name+'/'+str(seed)]
            net=restore(task,cfg,seed,parent)
            ck=digest(parent)
        else:
            name=spec['hypothesis'];cfg=spec['config']
            net=fit(task,cfg,seed,f,lock['normalizers'])
            ck=digest(f/'model.pt')
        per=evaluate(task,'dev',name,seed,net,f/'dev',writeback=cfg['writeback'])
        rows.append(per)
        save(f/'measurement.json',dict(seed=seed,weights=ck,domains=per.to_dict()))
    values=pd.concat(rows,axis=1).mean(1)
    ratios=values/pd.Series(load(PROTOCOL/(task+'-denominator.json')))
    result=dict(J=float(ratios.mean()),task=task,reference=lock['reference'],raw=values.to_dict(),
                ratios=ratios.to_dict(),worst=float(ratios.max()),seconds=time.perf_counter()-start,
                spec=spec,path=str(dst),commit=git('rev-parse','HEAD'),protocol=digest(PROTOCOL/'freeze.json'))
    save(dst/'measurement.json',result)
    return result

def verify_archive(task,stage,path,writeback,skip=None):
    rc=pd.read_csv(path/'receipts.csv.gz')
    costs=load(path/'cost.json');m=np.load(path/'leads.npz')['metrics']
    er=[]
    source=episodes(stage)
    fields=np.memmap(path/'fields.f32','f4','r').reshape(-1,2,2,20,32,64)
    assert len(rc)==len(m)==len(fields)==9*len(source)==costs['backbone_calls']
    for i,row in enumerate(source):
        obs=Observations(row);last=row['initial']
        for k in range(9):
            pos=i*9+k;r=rc.iloc[pos]
            b,z=fields[pos]
            assert (r.file,r.domain,int(r.start),int(r.k))==(row['file'],row['domain'],row['start'],k)
            assert r.h==last and r.revealed==(20*k if task=='B' else 0)
            assert r.issue_frame==20+20*k and abs(r.issue_time-(row['issue_time']+20*k*row['dt']))<1e-6
            assert sha(b.tobytes())==r.b and sha(z.tobytes())==r.z and r.offset==pos*fields[0].nbytes
            y=host(obs.label(k))[0];last=sha(y.tobytes()) if task=='B' else (r.z if writeback else r.b)
            e=y.astype('d')-b;d=z.astype('d')-b
            expected=np.stack([u.mean((-1,-2)) for u in (e*e,(e-d)**2,2*e*d,d*d)],axis=-1)
            np.testing.assert_allclose(m[pos],expected,rtol=1e-9,atol=1e-15)
            if k==skip:assert r.z==r.b
            er.append(dict(file=r.file,domain=r.domain,start=r.start,mse=expected[:,:,1].mean()))
    return means(pd.DataFrame(er))

def guard(task):
    check_lock();dst=destination(task);r=load(dst/'measurement.json')
    lock=load(PROTOCOL/(task+'-reference.json'))
    cfg=lock['configs'][lock['reference']] if r['spec'].get('reference') else r['spec']['config']
    rows=[verify_archive(task,'dev',dst/str(seed)/'dev',cfg['writeback']) for seed in SEEDS]
    ratios=pd.concat(rows,axis=1).mean(1)/pd.Series(load(PROTOCOL/(task+'-denominator.json')))
    assert np.isfinite(ratios).all() and np.isclose(ratios.mean(),r['J'],rtol=1e-10)
    if ratios.max()>1.02:raise ValueError(f'worst domain {ratios.idxmax()} ratio {ratios.max():.6f} exceeds 1.02')
    return dict(passed=True,J=float(ratios.mean()),physical_blocks=9*len(episodes('dev'))*len(SEEDS))
if __name__=='__main__':
    task,action=sys.argv[1:]
    print(json.dumps(measurement(task) if action=='measure' else guard(task)),flush=True)
