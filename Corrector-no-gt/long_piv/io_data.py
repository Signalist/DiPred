"""Traceable trajectory roles. Arrow payloads are memory-mapped and sliced only on explicit request."""
import hashlib
import fcntl
import json
import os
from pathlib import Path
import h5py
import numpy as np
import pyarrow as pa
import torch
import torch.nn.functional as F
from flow import RAW, records
from .acquire import CACHE, MD5, checksum

ROOT = Path(__file__).resolve().parent
RESULTS, WEIGHTS = ROOT/'results', ROOT/'weights'
REAL = Path(os.environ.get('REALPDEBENCH_ROOT', ROOT.parents[2]/'OLD/DATASET-5PDE'))
SEEDS = (7, 42, 109)
DOMAINS = ('cylinder', 'controlled_cylinder', 'foil', 'shang')
STARTS = (0, 1440, 2880)


def id_key(name):
    return tuple(map(float, Path(name).stem.split('_')))


def index_ids(domain, split):
    path = REAL/domain/'hf_dataset'/f'{split}_index_real.json'
    return {str(row['sim_id']) for row in json.loads(path.read_text())}


def role_ids(domain, role):
    if domain == 'naca':
        return sorted(r['file'] for r in records(role))
    if domain == 'shang':
        assert role == 'confirm'
        return ['Re413']
    train = sorted(index_ids(domain,'train'), key=id_key)
    if role == 'train':
        assert domain == 'cylinder'
        return [train[j] for j in np.linspace(0,len(train)-1,46).round().astype(int)]
    assert role == 'confirm'
    return sorted(index_ids(domain,'test') - set(train), key=id_key)


def inventory(domain):
    items = {}
    for path in sorted((REAL/domain/'hf_dataset'/'real').glob('*.arrow')):
        with pa.memory_map(str(path)) as src:
            options=pa.ipc.IpcReadOptions(included_fields=[0,3,4,5,13])
            for batch_id, batch in enumerate(pa.ipc.open_stream(src,options=options)):
                for row, name in enumerate(batch['sim_id'].to_pylist()):
                    assert name not in items
                    dims = [batch[k][row].as_py() for k in ('shape_t','shape_h','shape_w')]
                    ts = np.frombuffer(batch['t'][row].as_buffer(), '<f8')
                    dt = np.diff(ts)
                    assert len(ts)==dims[0] and np.allclose(dt,dt[0],atol=1e-9,rtol=1e-6) and dt[0]>0
                    items[name] = dict(path=path.name,batch=batch_id,row=row,dims=dims,dt=float(np.median(dt)))
    return items


def read_arrow(domain, name, meta, intervals):
    info=meta[name]
    path=REAL/domain/'hf_dataset'/'real'/info['path']
    with pa.memory_map(str(path)) as src:
        options=pa.ipc.IpcReadOptions(included_fields=[0,1,2])
        stream=pa.ipc.open_stream(src,options=options)
        for _ in range(info['batch']+1):
            batch=stream.read_next_batch()
        i=info['row']
        assert batch['sim_id'][i].as_py()==name
        fields=[]
        for k in ('u','v'):
            arr=batch[k]
            _,offsets,values=arr.buffers()
            dtype='<i8' if pa.types.is_large_binary(arr.type) else '<i4'
            left,right=np.frombuffer(offsets,dtype)[arr.offset+i:arr.offset+i+2]
            fields.append(np.frombuffer(values.slice(int(left),int(right-left)),'<f4').reshape(info['dims']))
        for start,length in intervals:
            assert start+length <= info['dims'][0]
            v=np.stack([a[start:start+length] for a in fields])
            assert np.isfinite(v).all(), (domain,name,start)
            yield F.interpolate(torch.from_numpy(v),size=(32,64),mode='area').numpy()


def train_cache(domain):
    CACHE.mkdir(exist_ok=True, parents=True)
    with (CACHE/f'train-{domain}.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _train_cache(domain)


def _train_cache(domain):
    name=CACHE/f'train-{domain}.npy'
    manifest=CACHE/f'train-{domain}.json'
    if name.exists() and manifest.exists():
        assert checksum(name,'sha256')==json.loads(manifest.read_text())['sha256']
        return np.load(name,mmap_mode='r')
    ids=role_ids(domain,'train')
    meta=inventory(domain) if domain!='naca' else None
    arr=np.lib.format.open_memmap(name.with_suffix('.tmp.npy'),mode='w+',dtype='f4',shape=(len(ids),3,2,260,32,64))
    provenance=[]
    for i,record in enumerate(ids):
        if domain=='naca':
            with h5py.File(RAW/record) as h:
                size=len(h['t'])
                starts=np.linspace(0,size-260,3,dtype=int)
                for j,s in enumerate(starts):
                    arr[i,j]=np.stack([h[c][s:s+260,::2,::2] for c in ('u','v')])
        else:
            size=meta[record]['dims'][0]
            starts=np.linspace(0,size-260,3,dtype=int)
            for j,v in enumerate(read_arrow(domain,record,meta,[(s,260) for s in starts])):
                arr[i,j]=v
        assert np.isfinite(arr[i]).all()
        provenance.append(dict(file=record,starts=starts.tolist(),sha256=hashlib.sha256(arr[i].tobytes()).hexdigest()))
    arr.flush()
    del arr
    name.with_suffix('.tmp.npy').replace(name)
    obj=dict(domain=domain,sha256=checksum(name,'sha256'),records=provenance)
    manifest.write_text(json.dumps(obj,indent=2)+'\n')
    (RESULTS/f'train_{domain}_sources.json').write_text(json.dumps(obj,indent=2)+'\n')
    return np.load(name,mmap_mode='r')


if __name__=='__main__':
    for d in ('naca','cylinder'):
        print(d,train_cache(d).shape,flush=True)
