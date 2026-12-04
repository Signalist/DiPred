"""Portable exact fields for the first registered expanded trajectory, fourth issue."""
import numpy as np
import torch
import pandas as pd
from .common import CACHE,OUT,parent
from research.window_transfer.verify import fieldhash


def save():
    first=parent.read_json(OUT/'expanded.json')['files'][0]
    name=first['file'];seed=42
    h,b,y=torch.load(CACHE/'panels'/(name+'.pt'))
    root=OUT/'scores'/'expanded'/str(seed)
    data=pd.read_csv(root/(name+'.csv.gz'))
    data=data[data.start==600]
    raw=np.memmap(CACHE/'issued'/'expanded'/str(seed)/(name+'.f32'),dtype='f4',mode='r').reshape(-1,10,2,20,32,64)
    dest=OUT/'example';dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/'observations.npz',H=h[3].numpy(),B=b[3].numpy(),Y=y[3].numpy())
    hashes={}
    for age in (1,2,3):
        fields={}
        for arm in ('map','oldB','GF'):
            row=data[(data.arm==arm)&(data.lag==age)].iloc[0]
            fields[arm]=raw[row.offset];assert fieldhash(fields[arm])==row.issued
            hashes[arm+str(age)]=row.issued
        np.savez_compressed(dest/('lag'+str(age)+'.npz'),**fields)
    parent.save_json(dest/'index.json',dict(file=name,seed=seed,start=600,issue=float(data.issue.iloc[0]),sha=hashes))


if __name__=='__main__':save()
