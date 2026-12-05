"""Issue the three locked candidates independently on the two source splits."""
import h5py
import pandas as pd
import torch
import numpy as np
from research.causal_amplitude.adapt import setup,Stream
from research.reset_innovation.common import RAW,previous,LinearHead,tape_file
from research.causal_amplitude.source import OUT as PRIOR
from .common import *

def replay(role):
    model=setup("dipred")
    head=LinearHead(previous("dipred")).cuda()
    out=CACHE/"source"/role;out.mkdir(parents=True,exist_ok=True)
    records=[]
    for row in rows(role):
        file=row["file"];start,n=layout(role,row)
        tape=torch.load(tape_file(role,file),map_location="cpu")
        stream=Stream(model,{"P1":("full3",.1),"P2":("direct_free",.1)})
        archive=np.lib.format.open_memmap(out/(file+".npy"),mode="w+",dtype="float32",shape=(n,3,2,20,32,64))
        with h5py.File(RAW/file) as src:
            h=field(src,start)[None].cuda();old=None
            for j in range(n):
                b=tape["b"]["dipred"][j:j+1].cuda()
                assert fingerprint(h)==tape["ids"][j][0] and fingerprint(b)==tape["ids"][j][1]
                p=b if old is None else b+head(h,b,(h-old)[:,None],None)
                ps=stream.issue(h,b,p);allp=torch.cat([p,ps["P1"],ps["P2"]])
                archive[j]=allp.cpu().numpy();archive.flush();issued=receipt(archive[j])
                delta,q=issue_moments(allp);ctx=context(h)
                y=field(src,start+20*(j+1))[None].cuda()
                a,base=reveal_moments(allp,delta,y)
                records.append(dict(role=role,file=file,re=row["re"],window=j+1,raw=fingerprint(b),
                    issue=issued,reveal=fingerprint(y),a1=a[0],a2=a[1],q11=q[0,0],q12=q[0,1],q22=q[1,1],
                    base=base,p1=float((allp[1]-y).double().square().mean()),p2=float((allp[2]-y).double().square().mean()),
                    **{f"h{i}":v for i,v in enumerate(ctx)}))
                stream.reveal(y);old=b;h=y
    d=pd.DataFrame(records)
    d.to_csv(OUT/f"source-{role}.csv.gz",index=False)
    if role=="val":
        prev=pd.read_csv(PRIOR/"validation-dipred.csv.gz")
        for k,col in [("full3","p1"),("direct_free","p2")]:
            v=prev[(prev.family==k)&(prev.step==.1)].merge(d,on=["file","window"])
            assert len(v)==290 and np.max(abs(v.mse-v[col]))<1e-9
    print(role,len(d),d.groupby("file")[["base","p1","p2"]].mean().mean().to_dict(),flush=True)

if __name__=="__main__":
    configure()
    with torch.inference_mode():
        for role in ("fit","val"):replay(role)
