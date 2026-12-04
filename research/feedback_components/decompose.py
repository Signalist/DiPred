"""Read already issued fields directly and verify hashes before attributing map gains."""
import numpy as np
import pandas as pd
import torch
from research.window_transfer.verify import fieldhash
from .common import *
from .metrics import metrics,PARTS,SPEC


def run(role):
    (h,b,y),ids,_,_=stream(role)
    source=w.read_json(OUT/'reference.json')['choice']['map']
    tag='map' if source=='mixed' else 'prior_map'
    rows=[];spectra=[]
    for seed in SEEDS:
        for name in dict.fromkeys(x[0] for x in ids):
            idx=[i for i,v in enumerate(ids) if v[0]==name]
            receipts=pd.read_csv(age.OUT/'scores'/role/str(seed)/(name+'.csv.gz'))
            raw=np.memmap(age.CACHE/'issued'/role/str(seed)/(name+'.f32'),mode='r',dtype='f4').reshape(-1,10,2,20,32,64)
            for k,i in enumerate(idx):
                rs=receipts[receipts.start==k*200];fields=[]
                for arm,lag in [('C0',0),(tag,min(k,1))]:
                    row=rs[(rs.arm==arm)&(rs.lag==lag)].iloc[0];a=raw[row.offset]
                    assert fieldhash(a)==row.issued
                    fields.append(torch.as_tensor(a.copy(),device=w.DEVICE)[None])
                part,_,freq=metrics(fields[1],fields[0],b[i:i+1],y[i:i+1],h[i:i+1])
                for j,band in enumerate(BANDS):
                    for c in (0,1):
                        rows.append(dict(cohort=cohort(role,ids[i][1]),file=name,seed=seed,k=k,band=band,ch=c,**dict(zip(PARTS,part[j,c]))))
                for c in (0,1):spectra.append(dict(file=name,seed=seed,k=k,ch=c,**dict(zip(SPEC,freq[c]))))
    pd.DataFrame(rows).to_csv(OUT/('decomp-'+role+'.csv.gz'),index=False)
    pd.DataFrame(spectra).to_csv(OUT/('spectrum-'+role+'.csv.gz'),index=False)
    print(role,'verified map decomposition',len(rows),flush=True)


if __name__=='__main__':
    w.setup()
    for role in ROLES:run(role)
