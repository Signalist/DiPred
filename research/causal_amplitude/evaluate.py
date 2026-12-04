"""Replay archived, actually issued raw fields. Each prediction is frozen before the HDF5 reveal."""
import hashlib
import json
import time
import h5py
import numpy as np
import pandas as pd
import torch
from research.reset_innovation.common import (WORK, OUT as OLD, WEIGHTS, RAW, field, fingerprint,
    layout, rows, write_json)
from .source import CACHE, OUT, configure
from .adapt import Stream, setup

REFS=["raw","base_full","base_none","old_joint_42","old_joint_7","old_joint_109",
      "innovation1","g0","earlier_observation","combined"]
METRICS=["mse","mean","dynamic","increment","A","Q"]

def measures(pred,y,base):
    residual=y.double()-pred.double()
    avg=residual.mean(2,keepdim=True)
    e=y.double()-base.double()
    delta=pred.double()-base.double()
    power=lambda t:t.square().mean((-1,-2))
    loss=power(residual)
    a=(2*e*delta).mean((-1,-2))
    q=power(delta)
    torch.testing.assert_close(power(e)-loss,a-q,rtol=1e-9,atol=1e-14)
    # Lead 1 compares to the same last observed true frame for both trajectories.
    inc=torch.diff(residual,dim=2,prepend=torch.zeros_like(residual[:,:,:1]))
    return torch.stack([loss,power(avg).expand_as(loss),power(residual-avg),power(inc),a,q],-1).cpu().numpy()

def panel(back,role):
    m=setup(back)
    steps=json.loads((OUT/f"steps-{back}.json").read_text())
    opts={k:(k,v) for k,v in steps.items()}
    opts.update(offline=("offline",0),fixed=("fixed",0),freeze4=("amp",steps["amp"]))
    if back=="dipred":opts["direct_fixed"]=("direct_free",0)
    tickets=pd.read_csv(OLD/f"issues-{role}-{back}.csv.gz").set_index(["file","window"])
    offset=torch.load(WEIGHTS/f"{back}-innovation1.pt",map_location="cuda")["offset"].view(1,2,20,1,1)*m["ck"]["scale"]
    metricsdir=OUT/"frames"/back/role
    metricsdir.mkdir(exist_ok=True,parents=True)
    archive_dir=CACHE/"issued"/role/back
    archive_dir.mkdir(exist_ok=True,parents=True)
    donor=setup("dipred") if back!="dipred" else None
    receipts=[]; updates=[];costs=[]
    for row in rows(role):
        file=row["file"];start,n=layout(role,row)
        old=np.load(WORK/"issued"/role/back/(file+".npy"),mmap_mode="r")
        stream=Stream(m,dict(opts))
        others={}
        if back!="dipred":
            vec=donor["b"]*(donor["b"].T@m["b"]).sign()
            # Keep recipient amplitude even when the output direction is replaced.
            rotate=m["b"]@vec.T
            replaced=dict(m,b=vec,w=m["w"]@rotate,now=m["now"]@rotate)
            others["donor_direction"]=Stream(replaced,{"donor_direction":("fixed",0),
                "donor_direction_adapt":("amp",steps["amp"])})
            others["donor_entire"]=Stream(donor,{"donor_entire":("fixed",0)})
        newkeys=list(opts)+[k for ss in others.values() for k in ss.policies]
        names=REFS+["g0_offset"]+newkeys
        archive=np.lib.format.open_memmap(archive_dir/(file+".npy"),mode="w+",dtype="float32",
            shape=(n,len(newkeys),2,20,32,64))
        frame=[]
        with h5py.File(RAW/file) as src:
            h=field(src,start)[None].cuda()
            for j in range(n):
                ticket=tickets.loc[(file,j+1)]
                original=old[j]
                assert hashlib.sha256(original).hexdigest()==ticket.published
                labels=ticket.models.split()
                ref=torch.from_numpy(original[[labels.index(k) for k in REFS]].copy()).cuda()
                b,p=ref[:1],ref[1:2]
                assert fingerprint(h)==ticket.history and fingerprint(b)==ticket.raw
                torch.cuda.synchronize();t=time.perf_counter()
                preds=stream.issue(h,b,p)
                for ss in others.values():preds.update(ss.issue(h,b,p))
                torch.cuda.synchronize();predict_ms=(time.perf_counter()-t)*1000
                new=torch.cat([preds[k] for k in newkeys])
                assert torch.isfinite(new).all()
                if j==0:assert torch.equal(new,p.expand_as(new))
                archive[j]=new.cpu().numpy();archive.flush()
                sha=hashlib.sha256(archive[j]).hexdigest()
                receipts.append(dict(file=file,window=j+1,history=ticket.history,raw=ticket.raw,
                    source_issue=ticket.published,new_issue=sha,models=" ".join(newkeys)))
                y=field(src,start+(j+1)*20)[None].cuda()
                inflated=ref[REFS.index("g0"):REFS.index("g0")+1]+(offset if j else 0)
                panel=torch.cat([ref,inflated,torch.from_numpy(archive[j].copy()).cuda()])
                frame.append(measures(panel,y,p))
                assert ((y-b)-((panel-b)+(y-panel))).abs().max()<1e-6
                if j>=5:stream.policies["freeze4"]=("amp",0)
                torch.cuda.synchronize();t=time.perf_counter()
                log=stream.reveal(y)
                if j>=5:stream.last_change.pop("freeze4",None)
                for ss in others.values():log.update(ss.reveal(y))
                torch.cuda.synchronize();update_ms=(time.perf_counter()-t)*1000
                costs.append(dict(file=file,window=j+1,predict_ms=predict_ms,update_ms=update_ms))
                for k,(fit,nxt) in log.items():
                    updates.append(dict(file=file,window=j+1,arm=k,fit_gain=fit,last_update_gain=nxt))
                h=y
        np.savez_compressed(metricsdir/(file+".npz"),values=np.stack(frame),arms=names,
                            metrics=METRICS,re=row["re"],start=start)
        print("sealed",role,back,file,n,sha[:12],flush=True)
    for label,records in [("issues",receipts),("updates",updates),("cost",costs)]:
        pd.DataFrame(records).to_csv(OUT/f"{label}-{role}-{back}.csv.gz",index=False)

if __name__=="__main__":
    configure()
    import sys
    with torch.inference_mode():
        for role in ("dev","test"):panel(sys.argv[1],role)
