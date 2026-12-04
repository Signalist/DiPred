"""Chronological inputs, physical coefficient transforms, and fit-only sufficient statistics."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from research.cross_backbone_residual.data import (BB, CACHE, MAN, OUT as PRIOR, PRIMARY, RAW, ROOT,
    Bank, configure, digest, field, fingerprint, layout, loadjson, predictor, rows, tape_file, write_json)
from research.cross_backbone_residual.linear import FOLDER, LinearHead, features

OUT=Path(__file__).parent/"results"
WEIGHTS=OUT/"weights"
WORK=CACHE.parent/"reset-innovation"
for folder in (OUT,WEIGHTS,WORK):
    folder.mkdir(parents=True,exist_ok=True)
SOURCE="8b30333dddf6ec1c016045a351ac21e84ad47814"
LAM=(0.,1e-5,.001,.01)
METHODS=("none","mean","dynamic","full","diagonal","shift10","point_none","point_mean","point_dynamic","point_full",
         "previous_prediction","earlier_observation","spatial_mean","residual_center")
SEEDS=(42,7,109)

def previous(back,kind="spatial_r",tag="ridge"):
    path=FOLDER/f"{back}-{kind}-0-{tag}.pt"
    lock="spatial-lock.json" if kind.startswith("spatial") else "linear-lock.json"
    assert digest(path)==loadjson(PRIOR/lock)[path.name]
    return torch.load(path,map_location="cpu")

def conv(x,w):
    return F.conv2d(F.pad(x,(1,1,1,1),mode="replicate"),w)

def base_features(h,b,mu,s):
    return features(h,b,torch.zeros_like(h)[:,None],s,mu)[:,1:81]

def physical_weights(ck):
    s=ck["scale"];mu=ck["mu"].reshape(2)
    w=ck["coef"][1:].T.contiguous().reshape(40,120,3,3).double()
    wh=w.new_zeros(40,2,20,3,3)
    wh[:,:,:19]=w[:,2:40].reshape(40,2,19,3,3)
    wb=w[:,40:80].reshape(40,2,20,3,3)
    wh[:,:,19]=w[:,:2]-wh[:,:,:19].sum(2)-wb.sum(2)
    intercept=s*ck["coef"][0].double()-(w[:,:2]*mu[None,:,None,None]).sum((1,2,3))
    return wh.flatten(1,2),wb.flatten(1,2),w[:,80:],intercept

def components(h,b,r,physical):
    wh,wb,wr,intercept=physical
    return [conv(x.flatten(1,2).double(),w).reshape_as(b) for x,w in zip((h,b,r),(wh,wb,wr))]+[
        intercept.reshape(1,2,20,1,1).expand_as(b)]

def folds():
    files=[row["file"] for row in rows("fit")]
    order=np.random.default_rng(4317).permutation(files)
    return {str(f):i%5 for i,f in enumerate(order)}

def patch(x):
    return F.unfold(F.pad(x,(1,1,1,1),mode="replicate"),3).transpose(1,2).reshape(-1,x.shape[1]*9)

def pixels(x):
    return x.flatten(1,2).permute(0,2,3,1).reshape(-1,40)

def add_bias(x):
    return torch.cat([torch.ones_like(x[:,:1]),x],1)

def path_stats(back,role,fold):
    return WORK/f"{back}-{role}-{fold}.pt"

@torch.no_grad()
def collect(back,role,benchmark=False):
    ids=folds()
    ck=previous(back);mu=ck["mu"].cuda();s=ck["scale"]
    load_start=time.perf_counter();bank=Bank(role,back);torch.cuda.synchronize()
    load_seconds=time.perf_counter()-load_start;times=[]
    for fold in (range(5) if role=="fit" else [0]):
        path=path_stats(back,role,fold)
        if path.exists() and not benchmark:continue
        t=time.perf_counter()
        # Intercept, Z 720, previous residual 360, earlier observation 360,
        # spatially averaged previous residual 40, supervised target 40.
        gram=torch.zeros(1521,1521,dtype=torch.float64,device="cuda")
        indices=[i for i in bank.warm if role!="fit" or ids[bank.meta[i][0]]==fold]
        for group in np.array_split(indices,(len(indices)+3)//4):
            h,b,m,_=bank.inputs(group,1);prev=bank.h[bank.ix[group,0]]
            earlier=(prev-h[:,:,-1:])/s
            z=base_features(h,b,mu,s);r=m[:,0]/s
            local=patch(torch.cat([z,r.flatten(1,2),earlier.flatten(1,2)],1))
            spatial=pixels(r.mean((-1,-2),keepdim=True).expand_as(h))
            v=add_bias(torch.cat([local,spatial,pixels((bank.y[group]-b)/s)],1)).double()
            gram.addmm_(v.T,v)
        torch.cuda.synchronize()
        times.append(dict(back=back,role=role,fold=fold,windows=len(indices),seconds=time.perf_counter()-t,
                          bank_load_seconds=load_seconds))
        if benchmark:
            saved=torch.load(path,map_location="cuda")
            torch.testing.assert_close(saved,gram,rtol=2e-12,atol=1e-6)
        else:torch.save(gram.cpu(),path)
        print("moments",back,role,fold,len(indices),flush=True)
    return times

def verify():
    paired=pd.read_csv(PRIOR/"paired.csv");matrix=pd.read_csv(PRIOR/"matrix.csv")
    historical=matrix.query("period=='warm' and draw=='point' and role in ['dev','test']")
    historical[historical.back.isin(PRIMARY)].to_csv(OUT/"prior-matrix.csv",index=False)
    audit=loadjson(PRIOR/"audit.json")
    assert audit["failed_rows"]==0 and audit["frame_rows"]==8582400
    files={role:[r["file"] for r in rows(role)] for role in ("fit","val","dev","test")}
    assert len(set(sum(files.values(),[])))==81
    universe={p.name for p in RAW.glob("*.h5")}
    checks=[]
    for back in PRIMARY:
        ck=previous(back);head=LinearHead(ck).cuda();physical=[v.cuda() for v in physical_weights(ck)]
        bank=Bank("val",back);ix=bank.warm[::19]
        h,b,m,mask=bank.inputs(ix,1);parts=components(h,b,m[:,0],physical)
        err=(sum(parts)-head(h,b,m,mask)).abs().max().item()
        x=features(h.double(),b.double(),m.double(),ck["scale"],ck["mu"].cuda().double())[:,1:]
        w=ck["coef"].cuda().double()
        normalized=(conv(x,w[1:].T.reshape(40,120,3,3))+w[0][None,:,None,None]).reshape_as(b)*ck["scale"]
        algebra=float((sum(parts)-normalized).abs().max())
        rms=float((sum(parts)-head(h,b,m,mask)).square().mean().sqrt())
        assert algebra<1e-10 and rms<1e-6
        cols=paired.query("back==@back and role=='test' and kind=='spatial_r' and tag=='ridge' and comparison=='vs_spatial_none_ridge'").iloc[0]
        checks.append(dict(back=back,physical_reconstruction_max=err,physical_rms=rms,float64_algebra_max=algebra,prior_independent=cols.gain,lo=cols.lo,hi=cols.hi))
    write_json(OUT/"sources.json",dict(source=SOURCE,priority="fit and calibration only for selection; both held roles historically used",
        files=files,folds=folds(),raw_directory_extra=sorted(universe-set(sum(files.values(),[]))),
        manifest=digest(ROOT/"metadata/manifest.json"),source_audit_sha=digest(PRIOR/"audit.json"),checks=checks,
        baseline_rules="Historical locked ridge and three confirm seeds for joint, warm and matched none. Read their archived issued fields.",
        fold_rule="shuffle whole fit files seed 4317, assign round-robin to five groups"))

if __name__=="__main__":
    configure();verify()
    for back in PRIMARY:
        for role in ("fit","val"):collect(back,role)
