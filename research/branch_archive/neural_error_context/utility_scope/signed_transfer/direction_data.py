"""Extract equal-energy signed opportunities from already issued, causal 20-frame forecasts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
CAD=HERE.parent/"cadence_train"
sys.path.insert(0,str(CAD))
from cadence_data import CACHE as ISSUED,REFS,device,file_hash,prepare
from fit_cadence import FIT,VALID

CACHE=Path(os.getenv("DIPRED_SIGNED_TRANSFER_CACHE","/tmp/dipred-signed-transfer-v1"))
DIRECTIONS=("native_perp","past_perp","native_raw","direct_perp","prior_perp","native_displaced")
BASES=("older_H","fforma6","empirical","persistence","past_mean")
TILE=8
V=2*TILE*TILE
EPS=1e-7

def tiles(x):
    n,c,t,h,w=x.shape
    assert c==2 and (h,w)==(32,64)
    return x.reshape(n,c,t,4,8,8,8).permute(0,2,3,5,1,4,6).reshape(n,t,4,8,V)

def physical(x):
    n,t,_,_,v=x.shape
    assert v==V
    return x.reshape(n,t,4,8,2,8,8).permute(0,4,1,2,5,3,6).reshape(n,2,t,32,64)

def rms(x):
    return x.square().mean(-1).clamp_min(0).sqrt()

def normalize(x):
    return x/rms(x).clamp_min(EPS)[...,None]

def dot(x,y):
    return (x*y).mean(-1)

def expand(x):
    return x.expand(-1,20,-1,-1,-1)

def project(x,basis):
    for e in basis:
        x=x-dot(x,e)[...,None]*e
    return x

def basis_from(h,refs):
    es=[]
    for name in BASES:
        d=tiles(refs[name])-h
        residual=project(project(d,es),es)
        scale=rms(residual)
        active=scale>torch.maximum(rms(d)*2e-4,d.new_tensor(EPS))
        q=normalize(residual)*active[...,None]
        es.append(q)
    return es

def by_ref(ref):
    return {name:ref[:,j] for j,name in enumerate(REFS)}

def features_from(x,support,refs):
    """Withheld future velocity is absent from this interface."""
    h=tiles(refs["fixed_H"])
    hist=tiles(x)
    b=rms(hist[:,-9:].diff(dim=1)).square().mean(1,keepdim=True).sqrt()
    spread=(hist[:,-10:]-hist[:,-10:].mean(1,keepdim=True)).square().mean((1,4),keepdim=False).sqrt()[:,None]
    floor=.025*(x-x.mean(2,keepdim=True)).square().mean((1,2,3,4),keepdim=True).sqrt()
    s=torch.maximum(torch.maximum(b,.22*spread),floor[:,0]).clamp_min(3e-6)
    unit=s.expand(-1,20,-1,-1)
    basis=basis_from(h,refs)
    past=expand(hist[:,-1:]-hist[:,-2:-1])
    raw=tiles(refs["native"])-h
    native=project(project(raw,basis),basis)
    direct=tiles(refs["strong_direct"])-h
    prior=tiles(refs["prior_final"])-h
    projected=[native,project(project(past,basis),basis),raw,project(project(direct,basis),basis),
               project(project(prior,basis),basis),native.roll((1,2),dims=(2,3))]
    original=[raw,past,raw,direct,prior,raw.roll((1,2),dims=(2,3))]
    motions=[hist[:,-1:]-hist[:,-2:-1],hist[:,-1:]-hist[:,-5:-4],hist[:,-5:-4]-hist[:,-9:-8],
             hist[:,-1:]-hist[:,-10:].mean(1,keepdim=True),hist[:,-10:].mean(1,keepdim=True)-hist[:,:10].mean(1,keepdim=True)]
    observed=tuple(tiles(support[:,j,:,6:8].mean(1)[:,:,None]) for j in (0,1,2))
    age=tuple(tiles(support[:,j,:,8:10].mean(1)[:,:,None]) for j in (0,1,2))
    helper=motions+list(observed+age)
    r=torch.linspace(.05,1,20,device=x.device).expand(len(x),4,8,20).permute(0,3,1,2)
    hf=h- hist[:,-1:]
    e=torch.cat((hf[:,:1],hf.diff(dim=1)),1)
    fixed=[r,r.square(),(s.log()+5.).expand_as(r),(b/s).expand_as(r),(spread/s).log1p().expand_as(r),
           (rms(hf)/unit).log1p(),(rms(e)/unit).log1p()]
    fixed.extend((rms(v)/s).log1p().expand_as(r) for v in motions)
    fixed.extend(rms(v).log1p().expand_as(r) for v in observed+age)
    fixed=torch.stack(fixed,-1)
    mags=[]; odds=[]; us=[]; usable=[]; projection=[]
    for i,(d,o) in enumerate(zip(projected,original)):
        energy=rms(d)
        keep=energy>torch.maximum(rms(o)*2e-4,energy.new_tensor(3e-7))
        u=normalize(d)*keep[...,None]
        z=[dot(u,normalize(a)) for a in helper+[hf,e]]
        q=torch.stack(z,-1).clamp(-1,1)
        desc=torch.stack(((energy/unit).log1p(),(rms(o)/unit).log1p(),(energy/rms(o).clamp_min(3e-7)).clamp(0,4),
                          keep.float()),-1)
        mags.append(torch.cat((fixed,desc,q.abs()),-1))
        odds.append(q)
        us.append(u)
        usable.append(keep)
        if i in (0,1,3,4):
            projection.append(torch.stack([dot(u,b).abs() for b in basis]).amax())
    # Match the normalized direction energy and retain all inactive tiles as explicit zeros.
    ua=torch.stack(us,1)
    ok=torch.stack(usable,1)
    energy_error=(rms(ua)-ok.float()).abs().amax()
    return dict(mag=torch.stack(mags,1),odd=torch.stack(odds,1),u=ua,ok=ok,unit=unit,h=h,
                energy_audit=energy_error,basis_audit=torch.stack(projection).amax())

def get_scope(role):
    path=CAD/f"{role}_identity.json"
    register=json.loads(path.read_text())
    assert register["refs"]==list(REFS)
    return register,path

def cache_path(role):
    register,source=get_scope(role)
    key=hashlib.sha256((file_hash(Path(__file__))+file_hash(source)).encode()).hexdigest()[:16]
    return CACHE/f"{role}_{key}.pt"

def subsets(pack,role):
    rows=pack["meta"]
    if role not in ("sim_fit","sim_validation"):
        return np.arange(len(rows))
    audit=json.loads((CAD/"pair_lineage.json").read_text())
    excluded={a["file"] for a in audit["files"] if a["role"]==role and not a["included"]}
    out=np.asarray([i for i,a in enumerate(rows) if a["domain"]+"/"+a["file"] not in excluded])
    assert len(out)%2==0
    return out

@torch.inference_mode()
def load(role):
    out=cache_path(role)
    if out.exists():
        return torch.load(out,map_location="cpu")
    register,source=get_scope(role)
    disk=ISSUED/register["cache"]
    assert disk.exists() and file_hash(disk)==register["sha"]
    pack=prepare(role)
    ix=subsets(pack,role)
    meta=[pack["meta"][k] for k in ix]
    if role in ("sim_fit","sim_validation"):
        for a,b in zip(meta[::2],meta[1::2]):
            assert (a["rate"],b["rate"],a["file"],a["time_observed"])==(1,2,b["file"],b["time_observed"])
        assert torch.equal(pack["x"][ix[::2],:,-1],pack["x"][ix[1::2],:,-1])
        assert torch.equal(pack["y"][ix[::2],:,1::2],pack["y"][ix[1::2],:,:10])
    data={k:[] for k in ("mag","odd","u","ok","unit","h","y","mom","risk","refs")}
    limits=np.zeros(2)
    for start in range(0,len(ix),16):
        idx=ix[start:start+16]
        x,s,b,y=(pack[k][idx].cuda().float() for k in ("x","support","refs","y"))
        z=features_from(x,s,by_ref(b))
        ea,ba=float(z.pop("energy_audit")),float(z.pop("basis_audit"))
        limits=np.maximum(limits,[ea,ba])
        h,e=z["h"],tiles(y)-z["h"]
        z["y"]=tiles(y)
        z["mom"]=dot(e[:,None],z["u"])/z["unit"][:,None]
        z["risk"]=e.square().mean(-1)
        z["refs"]=(b-y[:,None]).square().mean((2,4,5))
        for k in data:
            val=z[k].cpu()
            data[k].append(val.half() if k in ("mag","odd","u") else val)
    assert limits[0]<2e-6 and limits[1]<.003,limits
    r=dict(meta=meta,directions=DIRECTIONS,source=file_hash(source),issued_cache=register["sha"],
           **{k:torch.cat(v) for k,v in data.items()})
    CACHE.mkdir(exist_ok=True,parents=True)
    tmp=out.with_suffix(".part")
    torch.save(r,tmp)
    tmp.replace(out)
    receipt=dict(role=role,windows=len(meta),raw_cache=register["cache"],issued_cache_sha=register["sha"],
                 source_receipt_sha=file_hash(source),cache=out.name,new_denoises=0,
                 direction_energy_max_error=limits[0],history_projection_max_alignment=limits[1],
                 common_past_endpoint=(role in ("sim_fit","sim_validation")),code_sha=file_hash(Path(__file__)))
    (HERE/f"{role}_identity.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(role,len(meta),limits.tolist(),flush=True)
    return r

if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("roles",nargs="+",choices=FIT+VALID)
    cfg=a.parse_args()
    device()
    for role in cfg.roles:
        load(role)
