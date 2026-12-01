"""Role ledger and restricted loading of measured and simulated velocity trajectories."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import pyarrow as pa
import torch
from long_piv.io_data import REAL,id_key,index_ids,role_ids
from conditional_rollout.data import OUT as PRIOR,digest,save
from residual_evolution.score import window_stats

ROOT=Path(__file__).resolve().parent
OUT,WEIGHTS=ROOT/'results',ROOT/'weights'
CACHE=Path(os.environ.get('COMPLEMENT_CACHE',str(ROOT.parent/'.cache/complement')))
SEEDS=(7,42,109)
BASE='595ae1e0a07cef3e84638d34cd477eb685e51996'
H=1200

def ledger():
    old=json.loads((PRIOR/'roles.json').read_text())
    prior=json.loads((ROOT.parent/'long_piv/results/freeze.json').read_text())['cohorts']
    def files(rows):return {r['file'] for r in rows}
    domains={}
    roles={}
    def add(tag,d,kind,ids):
        roles[tag]=[dict(domain=d,kind=kind,file=n,re=id_key(n)[0]) for n in sorted(ids,key=id_key)]
    for k,new in [('fit','station_fit'),('dev','station_dev'),('new_cylinder','station_known')]:
        add(new,'cylinder','real',files(old[k]))
    add('past_cylinder','cylinder','real',files(prior['cylinder']))
    add('station_middle','cylinder','real',files(old['new_cylinder']))
    add('paired_sim','cylinder','numerical',files(old['new_cylinder']))
    for d in ('cylinder','controlled_cylinder','foil','fsi'):
        allids=set.union(*(index_ids(d,sp) for sp in ('train','val','test')))
        oldcases={r['file'] for rs in old.values() for r in rs if r['domain']==d}|files(prior.get(d,[]))
        domains[d]=dict(all=sorted(allids,key=id_key),prior_conditional=sorted({r['file'] for rs in old.values() for r in rs if r['domain']==d},key=id_key),
                        prior_long=sorted(files(prior.get(d,[])),key=id_key),unused_before_round=sorted(allids-oldcases,key=id_key))
        if d=='controlled_cylinder':
            fresh=allids-oldcases
            res=sorted({id_key(n)[0] for n in fresh})
            # Withhold entire Re from all new forced source fitting and selection. Reserve both interpolation and high-Re transfer.
            fit=set(res[i] for i in (0,2,5,8));dev=set(res[i] for i in (3,7));test=set(res)-fit-dev
            for group,subset in [('forced_fit',fit),('forced_dev',dev),('forced_test',test)]:
                add(group,d,'real',[n for n in fresh if id_key(n)[0] in subset])
            add('forced_transfer',d,'real',[n for n in fresh if id_key(n)[0] in test])
    save(OUT/'ledger.json',dict(parent=BASE,roles=roles,history=domains,stationary_backbone_train=role_ids('cylinder','train'),
          airfoil_backbone_train=role_ids('naca','train'),old_water_channel='single Re413, previously scored',old_airfoil='original NACA4418 development and historical test previously used'))
    print([(k,len(v),len({r['re'] for r in v})) for k,v in roles.items()],flush=True)

def records(tag):
    return json.loads((OUT/'ledger.json').read_text())['roles'][tag]

def storage(r):
    return CACHE/r['domain']/r['kind']/(Path(r['file']).stem+'.npy')

def prepare(domain,kind):
    dest=CACHE/f'index-{domain}-{kind}.json'
    if dest.exists():return json.loads(dest.read_text())
    meta={}
    for p in sorted((REAL/domain/'hf_dataset'/kind).glob('*.arrow')):
        with pa.memory_map(str(p)) as s:
            opts=pa.ipc.IpcReadOptions(included_fields=[0,3,4,5,13])
            for b,bt in enumerate(pa.ipc.open_stream(s,options=opts)):
                for i,name in enumerate(bt['sim_id'].to_pylist()):
                    t=np.frombuffer(bt['t'][i].as_buffer(),'<f8');dt=np.diff(t);assert np.allclose(dt,dt[0],rtol=1e-6,atol=1e-9)
                    shape=[int(bt[c][i].as_py()) for c in ['shape_t','shape_h','shape_w']]
                    meta[name]=dict(shard=p.name,batch=b,row=i,dt=float(np.median(dt)),shape=shape)
    save(dest,meta);return meta

def write_record(item):
    """Stage one contiguous Arrow shard on local scratch, limit resident memory, then atomically publish."""
    import shutil
    import tempfile
    import uuid
    r,meta=item
    d,kind,n=r['domain'],r['kind'],r['file']
    p=storage(r);p.parent.mkdir(exist_ok=True,parents=True)
    if not p.exists():
        src=REAL/d/'hf_dataset'/kind/meta['shard']
        opts=pa.ipc.IpcReadOptions(included_fields=[0,1,2])
        with tempfile.TemporaryDirectory(prefix='dipred-complement-') as scratch:
            local=Path(scratch)/'record.arrow'
            shutil.copyfile(src,local)
            with pa.memory_map(str(local)) as s:
                reader=pa.ipc.open_stream(s,options=opts)
                for _ in range(meta['batch']+1):b=reader.read_next_batch()
                i=meta['row']
                if b['sim_id'][i].as_py()!=n:raise ValueError(n)
                t,h,w=meta['shape']
                out=np.empty((2,t,32,64),dtype='f4')
                for j,k in enumerate(('u','v')):
                    v=np.frombuffer(b[k][i].as_buffer(),'<f4').reshape(t,h,w)
                    for start in range(0,t,100):
                        fields=torch.from_numpy(v[start:start+100].copy())[None]
                        out[j,start:start+100]=torch.nn.functional.interpolate(fields,size=(32,64),mode='area')[0].numpy()
                if not np.isfinite(out).all():raise ValueError(n)
                tmp=p.with_name(p.stem+'.'+uuid.uuid4().hex+'.part.npy')
                try:
                    np.save(tmp,out);tmp.replace(p)
                finally:
                    if tmp.exists():tmp.unlink()
    return dict(**r,**meta,sha256=digest(p))

def materialize(tag):
    if tag in ('station_known','station_middle','forced_test','forced_transfer','paired_sim'):
        from .seal import verify
        verify()
    from concurrent.futures import ThreadPoolExecutor
    rows=records(tag);metadata=prepare(rows[0]['domain'],rows[0]['kind'])
    with ThreadPoolExecutor(max_workers=int(os.environ.get('COMPLEMENT_IO_WORKERS',3))) as pool:
        info=list(pool.map(write_record,[(r,metadata[r['file']]) for r in rows]))
    save(OUT/f'data_{tag}.json',info);print(tag,len(info),flush=True)

def cases(tag,turn='eval'):
    rows=records(tag)
    starts=([0,220,440,660,880,1100,1320,1540,1760,1980,2200,2420,2640] if turn=='train'
            else ([1380] if tag=='station_middle' else [0,2770]))
    return [dict(r,start=s) for r in rows for s in starts]

def read(rows,start,count):
    return torch.from_numpy(np.stack([np.load(storage(r),mmap_mode='r')[:,r['start']+start:r['start']+start+count] for r in rows])).cuda()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('tasks',nargs='+')
    for task in parser.parse_args().tasks:
        ledger() if task=='ledger' else materialize(task)
