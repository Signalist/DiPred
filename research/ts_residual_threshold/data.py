"""Only current measured history and previously committed native fields are passed to inference."""
import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import torch
from research.revealed_residual_ts.data import CACHE,OUT,RAW,configure,field,fingerprint,layout,records
from research.revealed_residual_ts.model import selected
from research.residual_20to20.data import digest

HERE=Path(__file__).resolve().parent
RESULT=HERE/'results'
ARCHIVE=Path(os.getenv('DIPRED_THRESHOLD_ARCHIVE',str(CACHE.parent/'ts-residual-threshold')))
SEEDS=(42,7,109)
ROLES=('selection','locked12','historical22','short')

def read(path):
    return json.loads(path.read_text())

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def load_model(seed):
    return selected('ts',seed).requires_grad_(False).eval()

def groups(role):
    by={}
    for r in records(role):
        by.setdefault(layout(role,r),[]).append(r['file'])
    for (origin,n),files in by.items():
        for offset in range(0,len(files),6):
            yield origin,n,files[offset:offset+6]

class Source:
    def __init__(self,role,seed):
        self.root=CACHE/'issued'/'fixed'/role
        self.seed=seed
        self.recs=pd.read_csv(OUT/f'issues-fixed-{role}-42.csv.gz').set_index(['file','window'])

    def open(self,names):
        self.names=names
        self.handles=ExitStack()
        self.inputs=[self.handles.enter_context(h5py.File(RAW/f,'r')) for f in names]
        self.raw=[np.load(self.root/'42'/(f+'.npy'),mmap_mode='r') for f in names]
        self.replay=[np.load(self.root/str(self.seed)/(f+'.npy'),mmap_mode='r') for f in names]
        return self

    def __enter__(self):return self
    def __exit__(self,*args):self.handles.close()

    def observed(self,position):
        return torch.stack([field(h,position) for h in self.inputs]).cuda()

    def issued(self,j,name):
        which=self.raw if name=='raw' else self.replay
        i=self.recs.iloc[0].methods.split().index(name)
        a=torch.from_numpy(np.stack([r[j,i] for r in which])).cuda()
        if name=='raw':
            for f,t in zip(self.names,a):
                assert fingerprint(t)==self.recs.loc[(f,j+1),'raw']
        return a

    def history(self,h,j,origin):
        for f,t in zip(self.names,h):
            r=self.recs.loc[f,j+1]
            assert r.start==origin+20*j and fingerprint(t)==r.history
