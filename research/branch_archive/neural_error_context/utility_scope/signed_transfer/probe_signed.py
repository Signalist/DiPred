"""Fit grouped cross-validated signed alignment probes and score physical corrections."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from direction_data import HERE,CAD,DIRECTIONS,load,device,FIT,VALID

MODES=("fixed","motion","magnitude","signed","mispaired")
FOLDS=4
RIDGE=.035
AMP=.35
CAP=2.
PRIMARY=(0,1,2,3,4,5)
LEADS=np.arange(1,21)

def stable(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8],"little")

def folds(rows):
    table=pd.DataFrame(rows)
    assign={}
    for group,part in table.groupby("domain"):
        files=sorted(set(part.file),key=lambda name:stable(group+"/"+name))
        assign.update({(group,f):i%FOLDS for i,f in enumerate(files)})
    return np.asarray([assign[(a["domain"],a["file"])] for a in rows])

def parity(rows):
    return [1 if stable("signed transfer parity "+a["domain"]+"/"+a["file"])%2 else -1 for a in rows]

def design(p,ids,d,mode,train):
    m=p["mag"][ids,d].cuda().float()
    if mode=="fixed":
        return torch.ones_like(m[...,:1])
    if mode=="motion":
        m=m[...,:12]
    elif mode in ("signed","mispaired"):
        odd=p["odd"][ids,d].cuda().float()
        if train and mode=="mispaired":
            signs=torch.tensor(parity([p["meta"][i] for i in ids]),device=m.device,dtype=m.dtype)
            odd=odd*signs[:,None,None,None,None]
        m=torch.cat((m,odd),-1)
    return torch.cat((m,torch.ones_like(m[...,:1])),-1)

def weights(p):
    t=pd.DataFrame(p["meta"])
    w=t.groupby(["domain","file"]).file.transform("size").to_numpy()
    observed=p["unit"].square().mean((1,2,3)).numpy()
    count=t.groupby("domain").file.transform("nunique").to_numpy()
    return torch.as_tensor(1./(w*observed*count),dtype=torch.float32)


def moments(p,d,mode,w,ids):
    coefficients=None
    for start in range(0,len(ids),64):
        ix=ids[start:start+64]
        X=design(p,ix,d,mode,True).flatten(0,-2)
        y=p["mom"][ix,d].cuda().reshape(-1,1)
        weight=(w[ix,None,None,None].cuda()*p["unit"][ix].cuda().square()*p["ok"][ix,d].cuda()).reshape(-1,1)
        packed=torch.cat((X,y),1)
        num=(packed.T@(packed*weight)).double()
        coefficients=num if coefficients is None else coefficients+num
    return coefficients

def solve(gram):
    a,b=gram[:-1,:-1],gram[:-1,-1]
    weight=a[-1,-1].clamp_min(1e-12)
    mean=a[:-1,-1]/weight
    sd=(a.diag()[:-1]/weight-mean.square()).clamp_min(3.e-6).sqrt()
    shift=torch.diag(torch.cat((1/sd,sd.new_ones(1))))
    shift[:-1,-1]=-mean/sd
    ridge=torch.eye(len(a),dtype=a.dtype,device=a.device)*RIDGE*weight
    ridge[-1,-1]=0.
    return shift.T @ torch.linalg.solve(shift@a@shift.T+ridge,shift@b)

def forecast_stats(p,ids,d,a,mode):
    raw=[]
    for start in range(0,len(ids),48):
        ix=ids[start:start+48]
        x=design(p,ix,d,mode,False)
        u=p["unit"][ix].cuda()
        mom=p["mom"][ix,d].cuda()
        ok=p["ok"][ix,d].cuda()
        H=p["risk"][ix].cuda()
        q=(x@a.float()).clamp(-CAP,CAP)*ok
        unit=u.square()
        if mode=="oracle":
            raise ValueError("Oracle is added only after prediction")
        fixed=q.sign()*AMP
        best=mom.clamp(-CAP,CAP)*ok
        act=ok.float()
        stats=torch.stack((H,H+(q.square()-2*q*mom)*unit,H+(fixed.square()-2*fixed*mom)*unit,
                           H+(best.square()-2*best*mom)*unit,2*q*mom*unit,q.square()*unit,
                           mom*q.sign()*unit,act,act*(q*mom>0),mom*unit),dim=-1).mean((2,3)).cpu().numpy()
        for i,j in enumerate(ix):
            r=p["meta"][j].copy()
            for l,v in enumerate(stats[i]):
                raw.append(dict(r,lead=l+1,**dict(zip(("H","mse","fixed_energy_mse","oracle_mse","alignment","energy",
                                                         "fixed_polarity","active","correct","target_alignment"),map(float,v)))))
    return pd.DataFrame(raw)

def fit_folds(p,d,mode):
    f=folds(p["meta"])
    w=weights(p)
    blocks=[moments(p,d,mode,w,np.flatnonzero(f==k)) for k in range(FOLDS)]
    all_coeff=sum(blocks)
    stats=[]
    for k,b in enumerate(blocks):
        a=solve(all_coeff-b)
        q=forecast_stats(p,np.flatnonzero(f==k),d,a,mode)
        stats.append(q.assign(fold=k))
    return solve(all_coeff),pd.concat(stats,ignore_index=True)

def fit_joint(packs,d,mode):
    parts=[moments(p,d,mode,weights(p),np.arange(len(p["meta"]))) for p in packs]
    return solve(sum(parts))

def summarize(raw,out):
    metrics=["H","mse","fixed_energy_mse","oracle_mse","alignment","energy","fixed_polarity","active","correct","target_alignment"]
    raw["scope"]="all"
    same=raw.role.isin(["sim_fit","sim_validation"])&((raw.rate.eq(1)&raw.lead.mod(2).eq(0))|(raw.rate.eq(2)&raw.lead.le(10)))
    shared=raw[same].assign(scope="common")
    frame=pd.concat([raw,shared],ignore_index=True)
    g=["scope","role","domain","rate","direction","mode"]
    f=frame.groupby(g+["file"])[metrics].mean()
    f.to_csv(out/"probe_files.csv.gz")
    res=f.groupby(level=g).mean()
    for n in ("mse","fixed_energy_mse","oracle_mse"):
        res[n+"_gain_pct"]=100*(1-res[n]/res.H)
    res["sign_accuracy"]=res.correct/res.active
    res.to_csv(out/"probe_domains.csv")
    frame.groupby(g+["file","lead"])[metrics].mean().groupby(level=g+["lead"]).mean().to_csv(out/"probe_curves.csv")

def run(out):
    out.mkdir(exist_ok=True,parents=True)
    device()
    torch.backends.cuda.matmul.allow_tf32=False
    tr={r:load(r) for r in FIT}
    va={r:load(r) for r in VALID}
    fitfiles={(a["domain"],a["file"]) for p in tr.values() for a in p["meta"]}
    assert not fitfiles.intersection((a["domain"],a["file"]) for p in va.values() for a in p["meta"])
    checkpoints={}
    parts=[]
    for d in PRIMARY:
        for mode in MODES:
            if d>=2 and mode not in ("fixed","signed"):
                continue
            _,oof=fit_folds(tr["sim_fit"],d,mode)
            a=fit_joint(list(tr.values()),d,mode)
            frames=[oof]+[forecast_stats(p,np.arange(len(p["meta"])),d,a,mode).assign(fold=-1) for p in va.values()]
            parts.extend(p.assign(direction=DIRECTIONS[d],mode=mode) for p in frames)
            checkpoints[f"{DIRECTIONS[d]}/{mode}"]=a.cpu()
        print(DIRECTIONS[d],flush=True)
    outdata=pd.concat(parts,ignore_index=True)
    assert not outdata.duplicated(["role","domain","file","member","origin","rate","direction","mode","lead"]).any()
    outdata.to_csv(out/"probe_raw.csv.gz",index=False)
    summarize(outdata,out)
    torch.save(checkpoints,out/"probe_weights.pt")
    (out/"fit_receipt.json").write_text(json.dumps(dict(fold_count=FOLDS,cap=CAP,ridge=RIDGE,fixed_energy_amplitude=AMP,
       fit=list(FIT),validation=list(VALID),all_models_on_real_windows=True),indent=2)+"\n")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=lambda path:HERE/path,default=HERE/"probe")
    args=ap.parse_args()
    run(args.output)
