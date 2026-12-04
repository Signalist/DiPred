"""Score only source-promoted conditional transfers relative to identical locked forecasts."""
import hashlib
import h5py
import numpy as np
import pandas as pd
import torch
from .common import PRIMARY,OUT,WORK,RAW,configure,loadjson,rows,layout,field,fingerprint,base_features,digest,write_json
from .innovation import flow,aux_fields
from .matched import spatial
from .evaluate import metrics

def correction(ck,h,b,r,state=None):
    if state is None:state=int(torch.bucketize(flow(h),ck["bounds"]))
    z=base_features(h,b,ck["mu"],ck["scale"])
    a,g0=aux_fields(ck["aux"],z);u=r/ck["scale"]-a
    w=ck["weights"][state]
    t=spatial(u.flatten(1,2),w[1:])+w[0][None,:,None,None]
    return (g0+t.reshape_as(b))*ck["scale"]

@torch.inference_mode()
def panel(back,role):
    ck=torch.load(OUT/f"gate-{back}.pt",map_location="cuda")
    old_receipt=pd.read_csv(OUT/f"issues-{role}-{back}.csv.gz").set_index(["file","window"])
    refs=["raw","base_none","base_full","g0"]
    rec=[];frames=[]
    for row in rows(role):
        file=row["file"];base=WORK/"issued"/role/back
        archive=np.load(base/(file+".npy"),mmap_mode="r")
        names=old_receipt.loc[(file,1),"models"].split();idx=[names.index(k) for k in refs]
        target=base/(file+".gate.npy");start,n=layout(role,row)
        pred=np.lib.format.open_memmap(target,mode="w+",dtype="float32",shape=(n,2,20,32,64))
        with h5py.File(RAW/file) as src:
            h=field(src,start)[None].cuda();old=None
            for j in range(n):
                fixed=torch.from_numpy(archive[j,idx].copy()).cuda();b=fixed[:1]
                ticket=old_receipt.loc[(file,j+1)]
                assert fingerprint(h)==ticket.history and fingerprint(b)==ticket.raw
                state=int(torch.bucketize(flow(h),ck["bounds"]));p=b
                if j:
                    p=b+correction(ck,h,b,h-old,state)
                pred[j]=p[0].cpu().numpy();pred.flush()
                rec.append(dict(file=file,window=j+1,history=ticket.history,raw=ticket.raw,published=fingerprint(p)))
                y=field(src,start+(j+1)*20)[None].cuda()
                tab=metrics(torch.cat([fixed,p]),y,refs+["gated"]).iloc[-40:].copy()
                actual=((y.cpu().numpy()[0].astype(np.float64)-pred[j])**2).mean((-2,-1)).reshape(-1)
                np.testing.assert_allclose(actual,tab.mse.to_numpy(),atol=1e-13,rtol=1e-10)
                tab["model"]="gated";tab["channel"]=np.repeat(["u","v"],20);tab["lead"]=np.tile(np.arange(1,21),2)
                frames.append(tab.assign(file=file,re=row["re"],window=j+1,flow_bin=state))
                old=b;h=y
    q=pd.concat(frames,ignore_index=True);assert len(q)==12*30*40
    q.to_csv(OUT/f"gated-frames-{role}-{back}.csv.gz",index=False,float_format="%.10g")
    pd.DataFrame(rec).to_csv(OUT/f"gated-issues-{role}-{back}.csv.gz",index=False)
    print(role,back,len(q),flush=True)

if __name__=="__main__":
    import time
    configure()
    for b in PRIMARY:
        while not (OUT/f"gate-{b}.json").exists():time.sleep(3)
    write_json(OUT/"gate-lock.json",{b:dict(weight=digest(OUT/f"gate-{b}.pt"),**loadjson(OUT/f"gate-{b}.json")) for b in PRIMARY})
    for b in PRIMARY:
        if loadjson(OUT/f"gate-{b}.json")["promote"]:
            for role in ("dev","test"):
                while not (OUT/f"replay-{role}-{b}.json").exists():time.sleep(3)
                panel(b,role)
