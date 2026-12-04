"""Outer complete-Re replay. Predictions are written and flushed before reading the next HDF5 block."""
import hashlib
import json
import sys
import time
import h5py
import numpy as np
import pandas as pd
import torch
from research.reset_innovation.common import OUT as OLD, WORK, RAW, field, fingerprint, layout, rows
from research.causal_amplitude.source import OUT as PRIOR, CACHE as PREVCACHE
from research.causal_amplitude.adapt import setup,Stream as Ordinary
from .common import OUT,CACHE,configure
from .stream import Stream

def metrics(pred,y,base,strong):
    err=y.double()-pred.double();ref=y.double()-base.double();online=y.double()-strong.double()
    lead=err.square().mean((-2,-1))
    def parts(v):
        avg=v.mean(2,keepdim=True)
        return [v,avg,v-avg,torch.diff(v,dim=2,prepend=torch.zeros_like(v[:,:,:1]))]
    out=[]
    for e,b,o in zip(parts(err),parts(ref),parts(online)):
        axes=(2,3,4)
        loss=e.square().mean(axes)
        v=[loss]
        for reference in (b,o):
            d=reference-e
            A=(2*reference*d).mean(axes);Q=d.square().mean(axes)
            assert (reference.square().mean(axes)-loss-A+Q).abs().max()<1e-11
            v.extend([A,Q])
        out.append(torch.stack(v,-1))
    return lead.cpu().numpy(),torch.stack(out,2).cpu().numpy()

def csv(path,records):
    pd.DataFrame(records).to_csv(path,index=False,float_format="%.10g",compression={"method":"gzip","compresslevel":2})

def panel(back,role):
    lock=json.loads((OUT/"lock-dipred.json").read_text())
    m=setup(back)
    site=None
    if back=="dipred":
        site=m["w"].new_tensor(json.loads((OUT/"site-lock.json").read_text())["alpha"])
    else:assert lock["confirm"]
    tickets=[pd.read_csv(root/f"issues-{role}-{back}.csv.gz").set_index(["file","window"]) for root in (OLD,PRIOR)]
    logs=[];updates=[];times=[]
    out=OUT/"raw"/back/role;out.mkdir(parents=True,exist_ok=True)
    dest=CACHE/"issued"/back/role;dest.mkdir(parents=True,exist_ok=True)
    for row in rows(role):
        file=row["file"];start,n=layout(role,row)
        old=np.load(WORK/"issued"/role/back/(file+".npy"),mmap_mode="r")
        prior=np.load(PREVCACHE/"issued"/role/back/(file+".npy"),mmap_mode="r")
        st=Stream(m,lock,site,back!="dipred")
        extra=Ordinary(m,{"full3":("full3",lock["ordinary_step"]),"direct_free":("direct_free",.1)}) if back!="dipred" else None
        add=st.methods+(list(extra.policies) if extra else [])
        archive=np.lib.format.open_memmap(dest/(file+".npy"),mode="w+",dtype="float32",shape=(n,len(add),2,20,32,64))
        comps=[];leads=[]
        with h5py.File(RAW/file) as f:
            h=field(f,start)[None].cuda()
            for j in range(n):
                t0,t1=[t.loc[(file,j+1)] for t in tickets]
                def retrieve(array,ticket,digest,names):
                    assert hashlib.sha256(array).hexdigest()==digest
                    keys=ticket.models.split()
                    return {k:torch.from_numpy(array[keys.index(k)].copy())[None].cuda() for k in names}
                past=retrieve(old[j],t0,t0.published,["raw","base_full","base_none","old_joint_42","old_joint_7","old_joint_109"])
                keep=["amp","site"]+([] if extra else ["full3","direct_free"])
                past.update(retrieve(prior[j],t1,t1.new_issue,keep))
                b,p=past["raw"],past["base_full"]
                assert fingerprint(h)==t0.history==t1.history and fingerprint(b)==t0.raw==t1.raw
                torch.cuda.synchronize();tic=time.perf_counter()
                new=st.issue(h,b,p)
                if extra:new.update(extra.issue(h,b,p))
                torch.cuda.synchronize();issue_time=time.perf_counter()-tic
                preds=torch.cat([new[k] for k in add])
                if j==0:assert torch.equal(preds,p.expand_as(preds))
                archive[j]=preds.cpu().numpy();archive.flush()
                sha=hashlib.sha256(archive[j]).hexdigest()
                logs.append(dict(file=file,window=j+1,history=t0.history,raw=t0.raw,source=t0.published,
                                 previous=t1.new_issue,published=sha,models=" ".join(add)))
                y=field(f,start+(j+1)*20)[None].cuda()
                names=list(past)+add
                allp=torch.cat([torch.cat(list(past.values())),torch.from_numpy(archive[j].copy()).cuda()])
                strong=allp[names.index(lock["ordinary"]):names.index(lock["ordinary"])+1]
                # Single-window incremental solver must reproduce the ordinary direct-free readout.
                assert (allp[names.index("single")]-allp[names.index("direct_free")]).abs().max()<2e-7
                lead,components=metrics(allp,y,p,strong)
                leads.append(lead);comps.append(components)
                torch.cuda.synchronize();tic=time.perf_counter()
                recs=st.reveal(y)
                if extra:extra.reveal(y)
                torch.cuda.synchronize()
                times.append(dict(file=file,window=j+1,issue_ms=1000*issue_time,reveal_ms=1000*(time.perf_counter()-tic)))
                updates.extend(dict(file=file,window=j+1,**rec) for rec in recs)
                h=y
        ix=pd.MultiIndex.from_product([range(1,n+1),names,["u","v"],range(1,21)],
                                      names=["window","arm","channel","lead"])
        table=pd.DataFrame({"mse":np.array(leads).reshape(-1)},index=ix).reset_index()
        csv(out/(file+"-leads.csv.gz"),table)
        ix=pd.MultiIndex.from_product([range(1,n+1),names,["u","v"],["total","mean","dynamic","increment"]],
                                      names=["window","arm","channel","component"])
        table=pd.DataFrame(np.array(comps).reshape(-1,5),index=ix,columns=["mse","A","Q","A_online","Q_online"]).reset_index()
        csv(out/(file+"-components.csv.gz"),table)
        print("sealed",back,role,file,sha[:12],flush=True)
    for tag,rec in [("receipts",logs),("updates",updates),("timing",times)]:
        csv(OUT/f"{tag}-{back}-{role}.csv.gz",rec)

if __name__=="__main__":
    configure()
    with torch.inference_mode():
        for role in ("dev","test"):panel(sys.argv[1],role)
