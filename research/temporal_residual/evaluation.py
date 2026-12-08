"""Scoring from issued fields. Each unobserved rollout owns its feedback path."""
import hashlib
from functools import lru_cache
import sys

import h5py
import numpy as np
import pandas as pd
import torch
from reliability.backbone import configure
from .conditional import ARMS, Conditional
from .data import CACHE, HERE, OUT, RAW, Native, read, correction, field, panel, records, simple
from .neural import FrameHead
from .screen import MODELS
from .spectral import Decoder

SEEDS=(42,7,109)
SHORT=("raw","simple","conv3","blind","random_shell","spectral","no_d","history","base","bd","d_only",
       "rank4","energy4","speed","amplitude","phase","conditioned_no_d","conditioned",
       "neural-local","neural-local_geom","neural-state","neural-state_geom","neural-state_random")
LONG=("raw","simple","conv3","spectral","speed","conditioned")


class Forecast:
    def __init__(self, name, seed, native):
        if name=="conditioned_swap":
            raise ValueError("Swapped windows are an offline diagnostic")
        self.name=name
        self.native=native
        self.simple=None if name=="raw" else simple(seed)
        self.head=None
        if name not in ("raw","simple"):
            ck=torch.load(MODELS/f"{name}-{seed}.pt",map_location="cpu")
            if name.startswith("neural-"):
                self.head=FrameHead(ck["arm"]).cuda().eval()
                self.head.load_state_dict(ck["model"])
            elif name in ARMS or name in ("envelope","orderless"):
                self.head=Conditional(ck)
            elif name.startswith("hind_"):
                from .hindcast import Hindcast
                self.head=Hindcast(ck,seed,native)
            elif name.startswith("tile"):
                from .tiles import TileDecoder
                self.head=TileDecoder(ck)
            else:
                self.head=Decoder(ck)

    def issue(self,h,b=None):
        if b is None: b=self.native(h.contiguous())
        if self.simple is None: return b,b
        d=correction(self.simple,h,b)
        out=b+d
        if self.head is not None:
            extra=self.head(h,b,d)
            if isinstance(extra,tuple): extra=extra[0]
            out=out+extra
        return out,b


def metrics(pred,y):
    # Physical field arithmetic in float64 after inference.
    e=pred.double()-y.double()
    dyn=e-e.mean(2,keepdim=True)
    k=torch.fft.rfft2(e,norm="ortho")
    fy=torch.fft.fftfreq(32,device=e.device)[:,None]
    fx=torch.fft.rfftfreq(64,device=e.device)[None,:]
    high=(fy.square()+fx.square()) >= .125**2
    weights=torch.ones_like(fx)*2;weights[:,[0,-1]]=1
    return torch.stack([e.square().mean((-1,-2)),dyn.square().mean((-1,-2)),
                        (k.abs().square()*high*weights).sum((-1,-2))/(32*64),
                        e[:,:,:,:,:32].square().mean((-1,-2)),
                        e[:,:,:,:,32:].square().mean((-1,-2))],-1).cpu().numpy()


def save_block(rows,meta,offset,arr):
    keys=("mse","dynamic","high","upstream","downstream")
    for m,v in zip(meta,arr):
        c,t=np.indices(v.shape[:2])
        cols={k:v[:,:,i].flatten() for i,k in enumerate(keys)}
        rows.append(pd.DataFrame(dict(file=m["file"],start=m["start"],lead=t.flatten()+1+offset,
                                      channel=c.flatten(),**cols)))


def check_role(role):
    if role in ("test","cylinder"):
        from .lock import verify
        verify()


@torch.no_grad()
def short(role, names=SHORT, seeds=SEEDS):
    check_role(role)
    h,b,y,meta=panel(role)
    for seed in seeds:
        for name in names:
            path=OUT/f"short-{role}-{name}-{seed}.csv.gz"
            if path.exists() or (name=="raw" and seed!=42): continue
            net=Forecast(name,seed,None)
            rows=[]
            for j in range(0,len(h),8):
                p,_=net.issue(h[j:j+8],b[j:j+8])
                save_block(rows,meta[j:j+8],0,metrics(p,y[j:j+8]))
            pd.concat(rows).to_csv(path,index=False)


def origins(role):
    if role=="cylinder":
        return [dict(file=r["file"],start=r["start"],external=True) for r in read(HERE/"cylinder.json")]
    return [dict(file=r["file"],start=int(s))
            for r in records()[role]
            for s in (np.linspace(0,r["frames"]-200,5).round().astype(int) if role=="fit" else [40,240])
            if s+200<=r["frames"]]


@lru_cache(maxsize=1024)
def measured(file,start):
    # Evaluator-side read-through cache, accessed only at initialisation or at a scoring boundary.
    with h5py.File(RAW/file,"r") as src:
        return field(src,start,20)


@lru_cache(maxsize=7)
def cylinder_fields(file):
    return torch.load(CACHE/f"cylinder-{file}.pt",map_location="cpu")


def load_block(meta,j):
    if meta[0].get("external"):
        return torch.stack([cylinder_fields(m["file"])[:,20*j:20*(j+1)] for m in meta]).cuda()
    return torch.stack([measured(m["file"],m["start"]+20*j) for m in meta]).cuda()


def fingerprint(x):
    return hashlib.sha256(x.contiguous().cpu().numpy().tobytes()).hexdigest()


@torch.no_grad()
def long(role,names=LONG,seeds=SEEDS,protocols=("unobserved","lttta")):
    check_role(role)
    native=Native()
    meta=origins(role)
    for seed in seeds:
        for name in names:
            if name=="raw" and seed!=42: continue
            for protocol in protocols:
                path=OUT/f"long-{role}-{protocol}-{name}-{seed}.csv.gz"
                if path.exists(): continue
                stateful=name.startswith("episode_")
                if stateful:
                    from .episode import Episode
                    net=Episode(name,protocol,seed,native)
                else:
                    net=Forecast(name,seed,native)
                results,receipts=[],[]
                for off in range(0,len(meta),8):
                    ids=meta[off:off+8]
                    h=load_block(ids,0)
                    if stateful: net.reset(h)
                    issued=[]
                    for j in range(9):
                        p,b=net.issue(h)
                        if not torch.isfinite(p).all():
                            raise FloatingPointError((role,name,protocol,seed,off,j))
                        receipts.append(dict(batch=off,block=j+1,history=fingerprint(h),issued=fingerprint(p)))
                        if protocol=="unobserved":
                            issued.append(p)
                            h=p
                        else:
                            truth=load_block(ids,j+1)
                            save_block(results,ids,j*20,metrics(p,truth))
                            if stateful: net.reveal(truth)
                            h=truth
                    if protocol=="unobserved":
                        for j,p in enumerate(issued):
                            save_block(results,ids,j*20,metrics(p,load_block(ids,j+1)))
                pd.DataFrame(receipts).to_csv(OUT/f"receipt-{role}-{protocol}-{name}-{seed}.csv",index=False)
                pd.concat(results).to_csv(path,index=False)
                print(role,protocol,name,seed,flush=True)


if __name__=="__main__":
    configure()
    stage,role=sys.argv[1:3]
    names=sys.argv[3:] or (SHORT if stage=="short" else LONG)
    (short if stage=="short" else long)(role,names)
