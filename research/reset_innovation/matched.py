"""Restricted temporal/spatial readouts, all fitted with the same physical objective."""
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from .common import (PRIMARY, METHODS, LAM, OUT, WEIGHTS, configure, base_features, previous, conv,
                     path_stats, digest, write_json)

def eye(n):
    return torch.eye(n,dtype=torch.float64,device="cuda")

def stats(back):
    groups=[torch.load(path_stats(back,"fit",i),map_location="cuda") for i in range(5)]
    return groups,torch.load(path_stats(back,"val",0),map_location="cuda")

def spectral(g,c):
    ev,v=torch.linalg.eigh((g+g.T)/2)
    cutoff=ev[-1]*1e-12
    def solve(lam):
        inv=torch.where(ev>cutoff,1/ev,0.) if lam==0 else 1/(ev+lam)
        return v@(inv[:,None]*(v.T@c))
    return solve,int((ev>cutoff).sum())

def fits(moment,d,targets,ridges=LAM):
    m=moment/moment[0,0]
    avg=m[0,1:d];ym=m[0,targets]
    g=m[1:d,1:d]-torch.outer(avg,avg)
    c=m[1:d,targets]-torch.outer(avg,ym)
    solve,rank=spectral(g,c)
    for lam in ridges:
        w=solve(lam)
        yield lam,torch.cat([(ym-avg@w)[None],w]),rank

def temporal(mode):
    if mode=="mean":return torch.ones((20,1),dtype=torch.float64,device="cuda")/20**.5
    if mode=="dynamic":
        # Columns orthonormal and perpendicular to the time-constant vector.
        return torch.linalg.qr(eye(20)[:,:19]-eye(20)[:,19:20])[0]
    return eye(20)

def mapping(method,lead=None):
    """Raw moment columns → allowed design, plus maps to actual deployment feature lanes."""
    mode=method.replace("point_","")
    sites=eye(9)[:,4:5] if method.startswith("point_") else eye(9)
    z=torch.kron(eye(80),sites.contiguous())
    if mode=="none":r=z.new_empty(360,0)
    else:
        t=temporal(mode)
        if lead is not None:t=t[:,[(lead+(10 if mode=="shift10" else 0))%20]]
        residual_sites=eye(9)[:,4:5] if mode=="residual_center" else sites
        r=torch.kron(torch.kron(eye(2),t.contiguous()),residual_sites.contiguous())
    if mode=="spatial_mean":r=eye(40)
    az,ar=z.shape[1],r.shape[1]
    t=z.new_zeros(1521,1+az+ar+40)
    t[0,0]=1;t[1:721,1:1+az]=z;t[-40:,-40:]=eye(40)
    if ar:
        start={"earlier_observation":1081,"spatial_mean":1441}.get(mode,721)
        lane=t[:,1+az:1+az+ar]
        lane[start:start+r.shape[0]]=r
        if mode=="previous_prediction":
            lane[721:1081]=-r
            for c in range(2):
                lane[1+(2+19*c)*9:1+(2+19*(c+1))*9]=r[c*180:c*180+171]
    return t,z,r

def fit(back):
    groups,val=stats(back);train=sum(groups);ck=previous(back)
    logs=[];full_weights=None
    for method in METHODS:
        start=time.perf_counter();records={}
        separate=method in ("diagonal","shift10")
        for j in (range(20) if separate else [None]):
            transform,z,r=mapping(method,j)
            trg=list(range(40)) if j is None else [j,20+j]
            m=transform.T@train@transform;vm=transform.T@val@transform
            d=len(m)-40;yy=[d+i for i in trg]
            for lam,w,rank in fits(m,d,yy):
                if lam not in records:
                    records[lam]=dict(wz=z.new_zeros(720,40),wr=z.new_zeros(r.shape[0],40),bias=z.new_zeros(40),
                                      train=0.,val=0.,params=0,rank=0)
                v=records[lam];az=z.shape[1]
                v["wz"][:,trg]=z@w[1:1+az];v["wr"][:,trg]=r@w[1+az:];v["bias"][trg]=w[0]
                for tag,gram in [("train",m),("val",vm)]:
                    loss=(gram[yy,yy]-2*(w*gram[:d,yy]).sum(0)+(w*(gram[:d,:d]@w)).sum(0)).sum()
                    v[tag]+=float(loss/gram[0,0])*ck["scale"]**2/40
                v["params"]+=d*len(yy);v["rank"]+=rank*len(yy)
        best=min(records,key=lambda lam:records[lam]["val"])
        v=records[best]
        weights=dict(method=method,scale=ck["scale"],mu=ck["mu"],ridge=best,parameters=v["params"],
            **{k:v[k].float().cpu() for k in ("wz","wr","bias")})
        torch.save(weights,WEIGHTS/f"{back}-{method}.pt")
        for lam,v in records.items():
            logs.append(dict(back=back,method=method,ridge=lam,chosen=lam==best,train_mse=v["train"],val_mse=v["val"],
                             parameters=v["params"],rank_sum=v["rank"],fit_seconds=time.perf_counter()-start))
        print(back,method,best,records[best]["val"],flush=True)
    pd.DataFrame(logs).to_csv(OUT/f"matched-{back}.csv",index=False)

def spatial(x,w,kernel=3):
    if kernel==1:return F.conv2d(x,w.T.reshape(len(w.T),-1,3,3)[:,:,1:2,1:2].contiguous())
    return conv(x,w.T.reshape(len(w.T),-1,3,3))

def readout(w,h,b,*,residual=None,previous_prediction=None,earlier_observation=None):
    method=w["method"];s=w["scale"]
    z=base_features(h,b,w["mu"],s)
    kernel=1 if method.startswith("point_") else 3
    out=spatial(z,w["wz"],kernel)+w["bias"][None,:,None,None]
    if not method.endswith("none"):
        if method=="previous_prediction":u=(previous_prediction-h[:,:,-1:])/s
        elif method=="earlier_observation":u=(earlier_observation-h[:,:,-1:])/s
        else:u=residual/s
        x=u.flatten(1,2)
        if method=="spatial_mean":out=out+F.conv2d(x.mean((-2,-1),keepdim=True),w["wr"].T[:,:,None,None])
        else:out=out+spatial(x,w["wr"],kernel)
    if method=="combined":
        earlier=((earlier_observation-h[:,:,-1:])/s).flatten(1,2)
        out=out+spatial(earlier,w["we"])
    return s*out.reshape_as(b)

def fwl(back):
    """Same-sample FWL in patch-feature space. All 360 lag columns are partialled."""
    groups,val=stats(back);g=sum(groups);scale=previous(back)["scale"]
    idx=list(range(1081))+list(range(1481,1521))
    m=g[idx][:,idx];v=val[idx][:,idx];k=721;d=1081
    _,joint,_=next(fits(m,d,slice(d,None),(0.,)))
    _,aux,_=next(fits(m,k,slice(k,None),(0.,)))
    a,g0=aux[:,:360],aux[:,360:]
    t=torch.cat([-aux,eye(400)],0);err=t.T@m@t
    solver,rank=spectral(err[:360,:360]/m[0,0],err[:360,360:]/m[0,0])
    trans=solver(0.);staged=torch.cat([g0-a@trans,trans]);diff=joint-staged
    rec=dict(back=back,rank=rank,mean_train_rms=float((diff*(m[:d,:d]@diff)).sum().div(40*m[0,0]).clamp_min(0).sqrt())*scale,
         mean_val_rms=float((diff*(v[:d,:d]@diff)).sum().div(40*v[0,0]).clamp_min(0).sqrt())*scale)
    write_json(OUT/f"fwl-{back}.json",rec)

if __name__=="__main__":
    configure()
    for back in PRIMARY:fit(back);fwl(back)
