"""Check coverage of the published experiment and fingerprint each replay artifact."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from .data import OUT,HERE,CACHE,CFG,array_hash,read_json,save_json,digest


def verify_sets():
    sizes={'open':{'selection':13,'assessment':13,'external':13},
           'closed':{'assessment':18},
           'online':{'assessment':19,'external':19,'masked':6,'zero-residual':3},
           'frame':{'assessment':6}}
    for suite,roles in sizes.items():
        for role,models in roles.items():
            root=OUT/suite/role
            lengths=CFG['lengths'] if suite in ('open','closed') else (
                read_json(OUT/'selection.json')['C'] if suite=='online' else [200])
            audits=read_json(root/'audit.json')
            records=0
            for l in lengths:
                logs=list((root/str(l)).glob('*/*.npz'))
                assert len(logs)==models,(suite,role,l,len(logs))
                for f in logs:
                    meta=pd.read_csv(f.with_suffix('.csv.gz'))
                    records+=len(meta)
                    if suite=='online' and role in ('assessment','external') and f.parent.name.endswith('A1') and f.parent.name.startswith('direct'):
                        paired=pd.read_csv(f.parent.with_name(f.parent.name[:-1]+'0')/(f.stem+'.csv.gz'))
                        assert (meta.loc[meta.k==0,'issued']==paired.loc[paired.k==0,'issued']).all()
            assert records==audits['forecasts']
    reg=read_json(OUT/'external-stream.json')
    for r in reg['files']:
        p=CACHE/'external-stream'/(r['file']+'.pt')
        assert r['sha']==digest(p) and r['parent']==digest(CACHE/(r['file']+'.pt'))
        extra=torch.load(p,map_location='cpu')
        for entry in r['origins']:
            assert array_hash(extra[entry['k']])==entry['b']
    stats=pd.read_csv(OUT/'training.csv')
    idx=read_json(OUT/'weights/index.json')
    assert len(stats)==103 and len(idx['models'])==2*len(stats)
    for row in stats.itertuples():
        for tag in ('best','short'):
            r=read_json(OUT/row.path/'fit.json')
            assert idx['models'][row.path+'/'+tag+'.pt']==r[tag]
    for p in (OUT/'frame-200-mse.png',OUT/'frame-200-gain.png'):
        assert Image.open(p).size==(1600,640)
    assert digest(OUT/'example-200.npz')==read_json(OUT/'example-200.json')['archive_sha']


def manifest(check):
    output=OUT/'release-sha256.csv'
    files=sorted(p for p in HERE.rglob('*') if p.is_file() and p!=output and
                 '__pycache__' not in p.parts and p.suffix not in ('.pt','.pyc'))
    items=[(str(p.relative_to(HERE)),str(p.stat().st_size),digest(p)) for p in files]
    if check:
        with output.open() as fd: assert list(csv.reader(fd))[1:]==[list(x) for x in items]
    else:
        with output.open('w',newline='') as fd:
            w=csv.writer(fd,lineterminator='\n');w.writerow(['path','bytes','sha256']);w.writerows(items)
    print(len(items),'verified release files')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    verify_sets()
    manifest(args.check)
