"""Checkpoint shards, one representative issue and a portable artifact ledger."""
import argparse,csv,hashlib,io,tarfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .common import *
from .verify import mmap


def weights(mode):
    lock=read_json(OUT/'freeze.json')
    if (OUT/'map-freeze.json').exists():
        extra=read_json(OUT/'map-freeze.json')
        assert extra['original']==digest(OUT/'freeze.json')
        lock['arms']=lock['arms']+['map'];lock['weights'].update(extra['weights'])
    for arm in lock['arms']:
        pkg=OUT/'models'/(arm+'.tar.gz')
        matches=False
        if mode=='create' and pkg.exists():
            with tarfile.open(pkg) as a:
                matches=all(hashlib.sha256(a.extractfile(rel).read()).hexdigest()==lock['weights'][rel]
                            for rel in (f'fits/{arm}/{s}/best.pt' for s in SEEDS))
        if mode=='create' and not matches:
            pkg.parent.mkdir(exist_ok=True)
            with tarfile.open(pkg,'w:gz',compresslevel=3) as a:
                for s in SEEDS:
                    rel=f'fits/{arm}/{s}/best.pt'
                    v=(OUT/rel).read_bytes()
                    info=tarfile.TarInfo(rel);info.size=len(v)
                    a.addfile(info,io.BytesIO(v))
        with tarfile.open(pkg) as a:
            for s in SEEDS:
                rel=f'fits/{arm}/{s}/best.pt'
                content=a.extractfile(rel).read()
                assert hashlib.sha256(content).hexdigest()==lock['weights'][rel]
                if mode=='restore':
                    p=OUT/rel;p.parent.mkdir(exist_ok=True,parents=True)
                    if not p.exists() or digest(p)!=lock['weights'][rel]:
                        q=p.with_suffix('.partial');q.write_bytes(content);q.replace(p)


def example():
    (h,b,y),ids,prev,clock=stream('assessment')
    i=1;output={'H':h[i].cpu().numpy(),'B':b[i].cpu().numpy(),'Y':y[i].cpu().numpy(),
                'old_B':b[0].cpu().numpy(),'old_R':(y[0]-b[0]).cpu().numpy()}
    for tag in ['C0','none','GF','GF-zero','single','latent','two']:
        z=mmap('assessment',tag,42,len(ids))[i]
        info=pd.read_csv(OUT/'scores'/'assessment'/tag/'42.csv.gz').iloc[i]
        assert hashlib.sha256(z).hexdigest()==info.issued
        output[tag]=z
    # Two downloadable parts with the complete fields for this source and issue.
    for n,keys in enumerate([['H','B','Y','old_B','old_R'],['C0','none','GF','GF-zero','single','latent','two']]):
        np.savez_compressed(OUT/f'example-{n+1}.npz',**{k:output[k] for k in keys})
    save_json(OUT/'example.json',dict(file=ids[i][0],start=ids[i][2],seed=42,issue=float(clock[i]),
              field_layout='10 blocks x 2 channels x 20 frames x 32 x 64, H lacks block dimension'))


def ledger(check):
    path=OUT/'artifacts.csv'
    rows=[]
    for p in sorted(HERE.rglob('*')):
        if p.is_file() and p!=path and '__pycache__' not in p.parts and p.suffix not in ('.pt','.pyc'):
            rows.append((str(p.relative_to(HERE)),str(p.stat().st_size),digest(p)))
    if check:
        with path.open() as f:assert list(csv.reader(f))[1:]==[list(r) for r in rows]
    else:
        with path.open('w',newline='') as f:
            w=csv.writer(f,lineterminator='\n');w.writerow(['path','bytes','sha256']);w.writerows(rows)
    print(len(rows),'verified artifacts',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['create','restore','verify','example','ledger','check'])
    a=p.parse_args().action
    if a=='example':setup();example()
    elif a in ('ledger','check'):ledger(a=='check')
    else:weights(a)
