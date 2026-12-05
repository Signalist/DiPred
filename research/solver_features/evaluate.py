"""Replay authenticated published fields, archive every seed forecast, then read the HDF5 target."""
import hashlib
import json
import sys
import time
import h5py
import numpy as np
import pandas as pd
import torch
from research.reset_innovation.common import WORK,OUT as RESET,RAW,rows,layout,field,fingerprint
from research.causal_amplitude.source import CACHE as ACACHE,OUT as AMP
from research.update_mechanism.common import CACHE as UCACHE,OUT as UPDATE,design
from research.update_mechanism.evaluate import metrics
from .core import OUT,CACHE,columns,configure,get_model
from .validation import models
from .stream import FixedStream,NeuralStream

def entry(arr,j,receipt,key,arms):
    a=arr[j];assert hashlib.sha256(a).hexdigest()==receipt[key]
    names=receipt.models.split()
    return {k:torch.from_numpy(a[names.index(k)].copy())[None].cuda() for k in arms}

def timestamp():
    torch.cuda.synchronize();return time.perf_counter()

def run(back,role):
    nets=models(back);m=get_model(back)
    sd=torch.load(OUT/f"scale-{back}.pt",map_location="cuda")["sd"]
    strength=json.loads((OUT/f"strength-{back}.json").read_text())
    tickets=[pd.read_csv(path).set_index(["file","window"]) for path in [RESET/f"issues-{role}-{back}.csv.gz",
        AMP/f"issues-{role}-{back}.csv.gz",UPDATE/f"receipts-{back}-{role}.csv.gz"]]
    out=OUT/"raw"/back/role;out.mkdir(parents=True,exist_ok=True)
    dest=CACHE/"issued"/back/role;dest.mkdir(parents=True,exist_ok=True)
    logs=[];effects=[];ages=[];cost=[]
    for row in rows(role):
        name=row["file"];origin,n=layout(role,row)
        dirs=[WORK/"issued"/role/back,ACACHE/"issued"/role/back,UCACHE/"issued"/back/role]
        ars=[np.load(path/(name+".npy"),mmap_mode="r") for path in dirs]
        fs=FixedStream(m,sd)
        states={k:NeuralStream(net,unit,k[0]) for k,(net,unit) in nets.items()}
        newkeys=fs.arms+[f"{arm}-{seed}" for (kind,seed),st in states.items() for arm in st.arms+[kind+"_scaled"]]
        ar=np.lib.format.open_memmap(dest/(name+".npy"),mode="w+",dtype="float32",shape=(n,len(newkeys),2,20,32,64))
        leads=[];parts=[];old_error=None
        with h5py.File(RAW/name) as src:
            h=field(src,origin)[None].cuda()
            for j in range(n):
                t0,t1,t2=[t.loc[(name,j+1)] for t in tickets]
                ref=entry(ars[0],j,t0,"published",["raw","base_full"])
                ref.update(entry(ars[1],j,t1,"new_issue",["site","amp"]+(["full3","direct_free"] if back=="dipred" else [])))
                more=["query_trained"] if back=="dipred" else ["full3","direct_free"]
                ref.update(entry(ars[2],j,t2,"published",more))
                p,b=ref["base_full"],ref["raw"]
                assert fingerprint(h)==t0.history==t1.history==t2.history and fingerprint(b)==t0.raw==t1.raw==t2.raw
                x=None if old_error is None else design(m,h,b,p,old_error)[0]
                preds=fs.issue(x,p)
                for k,ix in fs.picks.items():
                    if ix:ages.append(dict(file=name,window=j+1,arm=k,
                        ages=" ".join(str(j-1-i) for i in ix),mean_age=np.mean([j-1-i for i in ix]),
                        distance=float(torch.stack([(fs.q-fs.desc[i]).square().mean() for i in ix]).mean())))
                for (kind,seed),st in states.items():
                    start=timestamp()
                    group=st.issue(None if x is None else x.float(),p)
                    duration=timestamp()-start
                    fixed=group[kind+"_fixed"]
                    group[kind+"_scaled"]=fixed+strength[f"{kind}-{seed}"]*(group[kind]-fixed)
                    preds.update({f"{k}-{seed}":v for k,v in group.items()})
                    cost.append(dict(file=name,window=j+1,kind=kind,seed=seed,operation="issue",ms=1000*duration))
                new=torch.cat([preds[k] for k in newkeys])
                if j==0:assert torch.equal(new,p.expand_as(new))
                ar[j]=new.cpu().numpy();ar.flush()
                logs.append(dict(file=name,window=j+1,raw=t0.raw,history=t0.history,
                    previous=t2.published,published=hashlib.sha256(ar[j]).hexdigest(),methods=" ".join(newkeys)))
                y=field(src,origin+20*(j+1))[None].cuda()
                keys=list(ref)+newkeys
                pred=torch.cat([torch.cat(list(ref.values())),torch.from_numpy(ar[j].copy()).cuda()])
                l,part=metrics(pred,y,p,ref["full3"]);leads.append(l);parts.append(part)
                old_error=y-p;e=columns(old_error)[0].double()
                fs.reveal(e)
                for (kind,seed),st in states.items():
                    start=timestamp();d=st.reveal(e);elapsed=timestamp()-start
                    cost.append(dict(file=name,window=j+1,kind=kind,seed=seed,operation="reveal_with_diagnostics",ms=1000*elapsed))
                    if d:effects.append(dict(file=name,window=j+1,kind=kind,seed=seed,**d))
                h=y
        for values,levels,last,cols in [(leads,range(1,21),"lead",["mse"]),
                (parts,["total","mean","dynamic","increment"],"component",["mse","A","Q","A_online","Q_online"])]:
            idx=pd.MultiIndex.from_product([range(1,n+1),keys,["u","v"],levels],names=["window","arm","channel",last])
            pd.DataFrame(np.array(values).reshape(-1,len(cols)),index=idx,columns=cols).to_csv(
                out/(name+"-"+last+".csv.gz"),float_format="%.10g",compression={"method":"gzip","compresslevel":2})
        print("archived",back,role,name,logs[-1]["published"][:12],flush=True)
    for key,records in [("receipts",logs),("effects",effects),("ages",ages),("cost",cost)]:
        pd.DataFrame(records).to_csv(OUT/f"{key}-{back}-{role}.csv.gz",index=False)

if __name__=="__main__":
    configure()
    with torch.inference_mode():run(sys.argv[1],sys.argv[2])
