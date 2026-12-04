"""Post-reveal diagnostics only. Decompose finite-subset risk at fixed mean sample age."""
import itertools
import sys
import json
import torch
import numpy as np
import pandas as pd
import h5py
from research.reset_innovation.common import WORK,OUT as OLD,RAW,rows,layout,field,fingerprint
from .common import OUT,collect,configure,fit,improve,design,columns,moments,get_model

def held(role):
    model=get_model("dipred")
    tickets=pd.read_csv(OLD/f"issues-{role}-dipred.csv.gz").set_index(["file","window"])
    for row in rows(role):
        file=row["file"];origin,n=layout(role,row)
        old=np.load(WORK/"issued"/role/"dipred"/(file+".npy"),mmap_mode="r")
        labs=tickets.loc[(file,1)].models.split()
        fields=torch.from_numpy(old[:,[labs.index("raw"),labs.index("base_full")]].copy()).cuda()
        b,p=fields[:,0],fields[:,1]
        with h5py.File(RAW/file) as src:w=torch.stack([field(src,origin+20*j) for j in range(n+1)]).cuda()
        assert all(tickets.loc[(file,j+1)].history==fingerprint(w[j]) for j in range(n))
        e=w[1:]-p
        x=design(model,w[1:-1],b[1:],p[1:],e[:-1])
        yield file,moments(x,columns(e[1:]).double(),model["w"])

def run(role):
    lam=json.loads((OUT/"lock-dipred.json").read_text())["ridge"]
    records=[]
    files=collect("dipred","val").items() if role=="val" else held(role)
    for file,g in files:
        if len(g)<=13:continue
        for k in [3,5,7,11,13]:
            # Every subset has center age 7. Enumerate all possible mirrored age pairs.
            sets=[sorted([6]+[i for d in pairs for i in (6-d,6+d)])
                  for pairs in itertools.combinations(range(1,7),(k-1)//2)]
            windows=torch.stack([g[j-13:j] for j in range(13,len(g))])
            s=windows[:,sets].mean(2)
            w=fit(s,lam);avg=w.mean(1)
            q=g[13:];fixed=q[:,84:,84:].diagonal(dim1=1,dim2=2).mean(1)
            risk=fixed-improve(q[:,None],w).mean(1)
            center=fixed-improve(q,avg)
            dw=w-avg[:,None]
            var=((q[:,None,:84,:84]@dw)*dw).sum((-2,-1)).mean(1)/40
            torch.testing.assert_close(risk-center,var,rtol=1e-8,atol=1e-14)
            for j,(l,c,v) in enumerate(zip(risk.tolist(),center.tolist(),var.tolist()),15):
                records.append(dict(file=file,window=j,count=k,subsets=len(sets),risk=l,
                    centroid_risk=c,subset_variance=v))
    d=pd.DataFrame(records);d.to_csv(OUT/f"posthoc-subset-{role}.csv.gz",index=False)
    print(role,(d.groupby("count")[["risk","centroid_risk","subset_variance"]].mean()*1e6).to_string(),flush=True)

if __name__=="__main__":
    configure()
    with torch.inference_mode():
        for role in sys.argv[1:]:run(role)
