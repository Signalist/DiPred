"""Within-file residual reassignment. Preserve each patch's mean and within-block energy."""
import numpy as np
import pandas as pd
import torch
from .common import OUT,panel,base_model,forecast,configure
from .diagnostics import pool,center,LAGS
from .identifiability import moments,best


def null_target(f,y,peer):
    r=y-f
    v=center(r)
    donor=v[peer]
    ratio=(pool(v.square())/pool(donor.square()).clamp_min(1e-20)).sqrt()
    ratio=ratio.repeat_interleave(8,-2).repeat_interleave(8,-1).unsqueeze(2)
    pseudo=f+r.mean(2,keepdim=True)+donor*ratio
    torch.testing.assert_close(pool((pseudo-f).square()),pool(r.square()),atol=2e-9,rtol=2e-4)
    return pseudo


def main():
    configure()
    base=base_model(42)
    rows=[]
    for role in ("fit","selection"):
        h,b,y,meta=panel(role)
        ix=[i for i in range(len(meta)) if role!="fit" or i%29 in (0,4,8,12,16,20,24,28)]
        f=forecast(base,h[ix],b[ix]).cpu()
        y=y[ix].cpu()
        frame=pd.DataFrame([meta[i] for i in ix])
        peer=np.arange(len(frame))
        for _,g in frame.groupby("file"):
            ids=g.sort_values("start").index.values
            peer[ids]=np.roll(ids,len(ids)//2)
        for tag,target in (("paired",y),("same_file_other_origin",null_target(f,y,peer))):
            for start in range(0,len(f),16):
                stats=moments(f[start:start+16],target[start:start+16],torch.arange(20))
                for a,b1 in [("odd","even"),("even","odd"),("early","late"),("late","early")]:
                    vv,vy,*_=stats[a]
                    k,g=best(vv,vy)
                    q,d,_,_,target2,err=stats[b1]
                    for orientation,idx in [("signed",k),("reversed",len(LAGS)-1-k)]:
                        loss=target2+(g**2*np.take_along_axis(q,idx,-1)-2*g*np.take_along_axis(d,idx,-1))[...,0]
                        for i,row in enumerate(frame.iloc[start:start+len(err)].itertuples()):
                            rows.append(dict(role=role,file=row.file,start=row.start,pair=tag,application=b1,
                                             orientation=orientation,mse=loss[i].mean(),base=err[i].mean()))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"oracle-null.csv.gz",index=False)
    df["split"]=np.where(df.application.isin(["odd","even"]),"interleaved","half")
    g=df.groupby(["role","split","pair","orientation","file"])[["mse","base"]].mean().groupby(level=[0,1,2,3]).mean()
    g["gain"]=100*(1-g.mse/g.base)
    g.to_csv(OUT/"oracle-null-summary.csv")
    print(g.gain.unstack().round(2))


if __name__=="__main__":
    main()
