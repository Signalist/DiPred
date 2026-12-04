"""Oracle transfer across target time and across acquisitions, without using the withheld half to fit."""
import numpy as np
import pandas as pd
import torch
from .common import OUT,panel,base_model,forecast,configure
from .diagnostics import LAGS,shift,pool,center


def moments(f,y,order):
    # No target centering using the other half of the window.
    target=y-f.mean(2,keepdim=True)
    v=center(f)
    masks={"all":slice(None),"odd":slice(None,None,2),"even":slice(1,None,2),
           "early":slice(0,10),"late":slice(10,20)}
    stats={k:[[],[],[],[]] for k in masks}
    for lag in LAGS:
        w=center(shift(v.index_select(2,order),lag).index_select(2,order.argsort()))
        mirror=center(shift(v.index_select(2,order),-lag).index_select(2,order.argsort()))
        symmetric=(w+mirror)*.5
        for key,m in masks.items():
            z=target[:,:,m]
            for buf,vec in zip((stats[key][:2],stats[key][2:]),(w[:,:,m],symmetric[:,:,m])):
                buf[0].append(pool(vec.square()))
                buf[1].append(pool(vec*z))
    result={}
    for key,m in masks.items():
        arrays=[torch.stack(q,-1).numpy() for q in stats[key]]
        result[key]=(*arrays,pool(target[:,:,m].square()).numpy(),pool((y-f)[:,:,m].square()).numpy())
    return result


def best(vv,vy):
    g=np.clip(vy/np.maximum(vv,1e-16),0,3)
    k=(g*g*vv-2*g*vy).argmin(-1)[...,None]
    return k,np.take_along_axis(g,k,axis=-1)


def main():
    configure()
    spec=base_model(42)
    orders={"physical":torch.arange(20),"scrambled":torch.randperm(20,generator=torch.Generator().manual_seed(812))}
    for_rows=[]
    for role in ("fit","selection"):
        h,b,y,meta=panel(role)
        # Eight equally indexed origins per train file; two original source-selection origins.
        ids=[i for i in range(len(meta)) if role!="fit" or i%29 in (0,4,8,12,16,20,24,28)]
        f=forecast(spec,h[ids],b[ids]).cpu()
        y=y[ids].cpu()
        frame=pd.DataFrame([meta[i] for i in ids])
        peer=np.arange(len(frame))
        for _,v in frame.groupby("file"):
            ii=v.sort_values("start").index.to_numpy()
            peer[ii]=np.roll(ii,len(ii)//2)
        for order_name,order in orders.items():
            batches=[moments(a,t,order) for a,t in zip(f.split(16),y.split(16))]
            moments_all={k:[np.concatenate(p) for p in zip(*(d[k] for d in batches))] for k in batches[0]}
            for match,k1,k2 in [("own","all","all"),("other_origin","all","all"),("interleaved","odd","even"),
                                  ("interleaved","even","odd"),("half","early","late"),("half","late","early")]:
                a,b0,av,ab,*_=moments_all[k1]
                q,d,sq,sd,target2,ref=moments_all[k2]
                if match=="other_origin":
                    a,b0,av,ab=[x[peer] for x in (a,b0,av,ab)]
                idx,g=best(a,b0)
                si,sg=best(av,ab)
                for decision,k,amp,vv,vy in [("signed",idx,g,q,d),("opposite_sign",len(LAGS)-1-idx,g,q,d),
                         ("even_only",si,sg,sq,sd),
                         ("gain_only",np.full_like(idx,len(LAGS)//2),
                          np.clip(b0[...,8:9]/np.maximum(a[...,8:9],1e-16),0,3),q,d)]:
                    loss=target2+(amp**2*np.take_along_axis(vv,k,-1)-2*amp*np.take_along_axis(vy,k,-1))[...,0]
                    for i,row in frame.iterrows():
                        for c,ch in enumerate(("u","v")):
                            for_rows.append(dict(role=role,file=row.file,start=row.start,group=row.group,channel=ch,
                                order=order_name,transfer=match,target=k2,operator=decision,native=ref[i,c].mean(),
                                mse=loss[i,c].mean(),abs_lag=np.abs(LAGS[k[i,c]]).mean()))
    out=pd.DataFrame(for_rows)
    out.to_csv(OUT/"oracle-transfer.csv.gz",index=False)
    f=out.groupby(["role","order","transfer","operator","file"])[["mse","native"]].mean()
    s=f.groupby(level=[0,1,2,3]).mean()
    s["gain"]=100*(1-s.mse/s.native)
    s.to_csv(OUT/"oracle-transfer-summary.csv")
    print(s.loc["selection"].gain.unstack().round(2))


if __name__=="__main__":
    main()
