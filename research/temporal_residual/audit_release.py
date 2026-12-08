"""Recompute registered raw slices, baseline issues, and public API confirmations."""
import sys
import time

import h5py
import numpy as np
import pandas as pd
import torch
from .data import CACHE,HERE,OUT,RAW,Native,field,panel,read,sha,write
from .deploy import Predictor
from .evaluation import fingerprint,load_block,metrics,origins,SEEDS
from .lock import verify


@torch.inference_mode()
def verify_short(lock):
    source=read(OUT/"source-test.json")
    assert sha(CACHE/"test.pt")==source["cache"]
    h,b,y,meta=panel("test");native=Native()
    for f in sorted({r["file"] for r in meta}):
        ids=[i for i,r in enumerate(meta) if r["file"]==f]
        with h5py.File(RAW/f) as src:
            windows=torch.stack([field(src,meta[i]["start"],40) for i in ids])
        for v,i in zip(windows,ids):
            assert fingerprint(v)==meta[i]["sha256"]
        assert torch.equal(windows.cuda(),torch.cat((h[ids],y[ids]),2))
        b2=torch.cat([native(chunk.contiguous()) for chunk in h[ids].split(8)])
        torch.testing.assert_close(b2,b[ids],rtol=0,atol=0)
    name=lock["winner"]["short"]
    largest=0.
    for seed in SEEDS:
        net=Predictor("short",seed)
        table=pd.read_csv(OUT/f"short-test-{name}-{seed}.csv.gz").set_index(["file","start","channel","lead"])
        for i in range(0,len(h),8):
            v=net(h[i:i+8])
            a=metrics(v,y[i:i+8])[:,:,:,0]
            for case,pred in zip(meta[i:i+8],a):
                expected=table.loc[(case["file"],case["start"])].mse.values.reshape(2,20)
                largest=max(largest,float(np.max(abs(pred-expected))))
    # Fresh native batching crosses some file boundaries while the source cache resets each file.
    assert largest < 1e-7,largest
    return dict(files=12,windows=len(h),seeds=3,max_lead_mse_difference=largest)


@torch.inference_mode()
def verify_long(lock,role):
    rows=[];cases=origins(role)
    for task in ("lttta","unobserved"):
        name=lock["winner"][task]
        for seed in SEEDS:
            net=Predictor(task,seed)
            saved=pd.read_csv(OUT/f"long-{role}-{task}-{name}-{seed}.csv.gz").set_index(["file","start","channel","lead"]).sort_index()
            receipt=pd.read_csv(OUT/f"receipt-{role}-{task}-{name}-{seed}.csv").set_index(["batch","block"])
            largest=0.
            for i in range(0,len(cases),8):
                ids=cases[i:i+8];x=load_block(ids,0);preds=[]
                if task=="unobserved":
                    preds=net(x).split(20,2)
                    errs=[metrics(v,load_block(ids,j+1))[:,:,:,0] for j,v in enumerate(preds)]
                else:
                    errs=[]
                    net.reset(x)
                    for j in range(9):
                        preds.append(net.issue())
                        errs.append(net.score_and_reveal(load_block(ids,j+1)).cpu().numpy())
                for j,v in enumerate(preds):
                    assert fingerprint(v)==receipt.loc[(i,j+1),"issued"]
                for case,pred in zip(ids,np.concatenate(errs,axis=2)):
                    ref=saved.loc[(case["file"],case["start"])].mse.values.reshape(2,180)
                    largest=max(largest,float(np.max(abs(pred-ref))))
            assert largest<1e-11
            rows.append(dict(role=role,task=task,seed=seed,files=len(set(v["file"] for v in cases)),origins=len(cases),
                             max_lead_mse_difference=largest))
    return rows


def tables(lock):
    rows=0
    for role,k in (("test","final"),("cylinder","external")):
        for task,names in lock[k].items():
            for name in names:
                for seed in ((42,) if name=="raw" else SEEDS):
                    prefix=f"short-{role}-" if task=="short" else f"long-{role}-{task}-"
                    z=pd.read_csv(OUT/f"{prefix}{name}-{seed}.csv.gz")
                    ncases=(144 if task=="short" else 24) if role=="test" else 7
                    leads=20 if task=="short" else 180
                    assert len(z)==ncases*2*leads and z.lead.min()==1 and z.lead.max()==leads
                    assert not z.duplicated(["file","start","channel","lead"]).any()
                    assert np.isfinite(z.select_dtypes("number")).all().all()
                    rows+=len(z)
    return rows


def main():
    lock=verify()
    for role in ("fit","validation","calibration"):
        assert sha(CACHE/f"{role}.pt")==read(OUT/f"source-{role}.json")["cache"]
    s=verify_short(lock)
    v=verify_long(lock,"test")+verify_long(lock,"cylinder")
    write(OUT/"release-audit.json",dict(lock_sha256=sha(OUT/"lock.json"),short=s,long=v,raw_rows_checked=tables(lock),
        torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
        split_files=lock["split_sizes"],python=sys.version,models=len(list((OUT/"models").glob("*.pt")))))


if __name__=="__main__": main()
