"""Whole-record roles and separately materialized prefixes and targets at the stored cadence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from long_piv.io_data import index_ids, role_ids, inventory, read_arrow, id_key, ROOT as PREVIOUS

ROOT = Path(__file__).resolve().parent
OUT, WEIGHTS = ROOT/'results', ROOT/'weights'
CACHE = Path(os.environ.get('CONDITIONAL_CACHE', str(ROOT.parent/'.cache/conditional-rollout')))
HORIZON = 1200

def digest(p):
    with Path(p).open('rb') as f:
        h=hashlib.sha256()
        for part in iter(lambda:f.read(1<<20), b''):
            h.update(part)
    return h.hexdigest()

def save(p,obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def roles():
    train=role_ids('cylinder','train')
    dev=set(train[1::4])
    eligible=sorted(index_ids('cylinder','train')-set(train),key=id_key)
    known=json.loads((PREVIOUS/'results/freeze.json').read_text())['cohorts']
    assert not set(eligible)&{r['file'] for r in known['cylinder']}
    design={role:[('cylinder',n) for n in names] for role,names in [
        ('fit',[n for n in train if n not in dev]),('dev',sorted(dev,key=id_key)),('new_cylinder',eligible)]}
    # Use whole new conditions for a geometry transfer, and a genuinely new dataset family.
    for domain in ('foil','fsi','controlled_cylinder'):
        old={r['file'] for r in known.get(domain,[])}
        seen={id_key(n)[0] for n in old}
        ids=sorted(index_ids(domain,'test')-old,key=id_key)
        groups={}
        for n in ids:
            re=id_key(n)[0]
            if re not in seen:
                groups.setdefault(re,[]).append(n)
        if domain=='fsi':
            groups={}
            # One measured run per condition, restrict choices to twelve independent Reynolds groups.
            for n in sorted(index_ids(domain,'test')-index_ids(domain,'train'), key=id_key):
                groups.setdefault(id_key(n)[0],[]).append(n)
        rkeys=sorted(groups)
        if len(rkeys)>12:
            rkeys=[rkeys[i] for i in np.linspace(0,len(rkeys)-1,12,dtype=int)]
        names=[ns[j] for k in rkeys for ns in [groups[k]] for j in sorted(set([0,len(ns)-1]))]
        if names: design['new_'+domain]=[(domain,n) for n in names]
    return design

def build_roles():
    meta={d:inventory(d) for d in ('cylinder','controlled_cylinder','foil','fsi')}
    obj={}
    for role,records in roles().items():
        obj[role]=[]
        for d,n in records:
            m=meta[d][n]; length=m['dims'][0]; horizon=min(HORIZON,(length//2-20)//20*20)
            assert horizon>=800,(d,n,length)
            starts=[0,length-horizon-20]
            obj[role].extend(dict(domain=d,file=n,re=id_key(n)[0],start=s,horizon=horizon,
                                  dt=m['dt'],shape=m['dims'],shard=m['path'],batch=m['batch'],row=m['row']) for s in starts)
    save(OUT/'roles.json',obj)

def dataset(role):
    return json.loads((OUT/'roles.json').read_text())[role]

def path(row,part):
    return CACHE/row['domain']/(Path(row['file']).stem+'_'+str(row['start'])+'_'+part+'.npy')

def cache(role):
    rows=dataset(role);info=[]
    if role.startswith('new_'):
        from .seal import verify
        verify()
    for r in rows:
        d,n=r['domain'],r['file']
        m={n:dict(dims=r['shape'],row=r['row'],batch=r['batch'],path=r['shard'])}
        p=path(r,'x');p.parent.mkdir(parents=True,exist_ok=True)
        arr=next(read_arrow(d,n,m,[(r['start'],20+r['horizon'])]))
        for label,values in [('x',arr[:,:20]),('y',arr[:,20:])]:
            target=path(r,label)
            np.save(target,values)
        info.append(dict(file=n,start=r['start'],x=digest(p),y=digest(path(r,'y'))))
    save(OUT/('data_'+role+'.json'),info)
    print('cached',role,len(info),flush=True)

def array(rows,label):
    return torch.from_numpy(np.stack([np.load(path(r,label)) for r in rows])).cuda()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tasks',nargs='+')
    for task in ap.parse_args().tasks:
        build_roles() if task=='roles' else cache(task)
