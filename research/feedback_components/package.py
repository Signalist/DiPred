"""Publish verified checkpoints and one complete portable sample; hash all other artifacts."""
import csv,hashlib,io,sys,tarfile
import numpy as np
import pandas as pd
from .common import *
from research.window_transfer.verify import fieldhash


def weights(action):
    lock=w.read_json(OUT/'A0-freeze.json')
    for a in lock['arms']:
        path=OUT/'models'/(a+'.tar.gz');path.parent.mkdir(exist_ok=True)
        names=[f'fits/{a}/{s}/best.pt' for s in SEEDS]
        if action=='pack':
            with tarfile.open(path,'w:gz',compresslevel=3) as archive:
                for name in names:
                    data=(OUT/name).read_bytes();entry=tarfile.TarInfo(name);entry.size=len(data)
                    archive.addfile(entry,io.BytesIO(data))
        with tarfile.open(path) as archive:
            for name,s in zip(names,SEEDS):
                data=archive.extractfile(name).read()
                assert hashlib.sha256(data).hexdigest()==lock['weights'][f'{a}/{s}']
                if action=='restore':
                    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
                    tmp=p.with_suffix('.partial');tmp.write_bytes(data);tmp.replace(p)


def example():
    role='expanded';file=w.read_json(age.OUT/'expanded.json')['files'][0]['file'];seed=42;k=3
    dest=OUT/'example';dest.mkdir(exist_ok=True)
    with np.load(CACHE/'conditions'/role/file/'3.npz') as data:
        np.savez_compressed(dest/'condition.npz',**{key:data[key] for key in data.files})
    y=np.load(CACHE/'conditions'/role/file/'3-label.npy')
    np.savez_compressed(dest/'reveal.npz',Y=y)
    names={'A0':('C0','map','matched','constant','Dfull','extraMean','pool'),'A1':('online_state','online_head','online_both')}
    hashes={}
    for phase,tags in names.items():
        rows=pd.read_csv(OUT/'scores'/phase/role/str(seed)/(file+'.csv.gz'))
        raw=np.memmap(CACHE/'issued'/phase/role/str(seed)/(file+'.f32'),mode='r',dtype='f4').reshape(-1,10,2,20,32,64)
        for tag in tags:
            row=rows[(rows.arm==tag)&(rows.k==k)].iloc[0];v=raw[row.offset]
            assert fieldhash(v)==row.issued
            np.savez_compressed(dest/(tag+'.npz'),issued=v);hashes[tag]=row.issued
    w.save_json(dest/'index.json',dict(role=role,file=file,seed=seed,k=k,issued=hashes))


def ledger(action):
    path=OUT/'artifacts.csv';rows=[['path','bytes','sha256']]
    for p in sorted(HERE.rglob('*')):
        if p.is_file() and p!=path and p.suffix not in ('.pt','.pyc'):
            rows.append([str(p.relative_to(HERE)),str(p.stat().st_size),w.digest(p)])
    if action=='ledger':
        with path.open('w') as f:csv.writer(f,lineterminator='\n').writerows(rows)
    else:
        with path.open() as f:assert list(csv.reader(f))==rows
    print(len(rows)-1,'artifacts',flush=True)


if __name__=='__main__':
    action=sys.argv[1]
    if action in ('pack','restore','weights'):weights(action)
    elif action=='example':example()
    elif action in ('ledger','check'):ledger(action)
    else:raise ValueError(action)
