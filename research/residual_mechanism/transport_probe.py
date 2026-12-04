"""Can a displaced fluctuation from the measured boundary explain and predict the residual?"""
import numpy as np
import pandas as pd
import torch
from .common import OUT,base_model,panel,forecast,configure
from .diagnostics import pool,center,features,fit_ridge

OFFSETS=[(x,y) for x in (-2,0,2) for y in (-2,0,2)]
ZERO=OFFSETS.index((0,0))


def displaced(src,x,y):
    iy=(torch.arange(32,device=src.device)+y).clamp(0,31)
    ix=(torch.arange(64,device=src.device)+x).clamp(0,63)
    return src.index_select(-2,iy).index_select(-1,ix)


def chunks(h,b,f,y,at):
    src=center(h)[:,:,at:at+1]
    features0=features(h,b,f)
    rows=[]
    for band in range(4):
        r=(y-f)[:,:,band*5:band*5+5]
        # Patchwise sufficient statistics preserve drift of static spatial patterns and signed overlap.
        p,d,a=[],[],[]
        for x,dy in OFFSETS:
            v=displaced(src,x,dy)
            p.append(pool(v.square()))
            d.append(pool(v*r))
            a.append(pool(v*(f[:,:,band*5:band*5+5]-h.mean(2,keepdim=True))))
        v,d,a=[torch.stack(z,-1) for z in (p,d,a)]
        g=(d/v.clamp_min(1e-15)).clamp(-2,2)
        benefit=2*g*d-g.square()*v
        norms=pool((f[:,:,band*5:band*5+5]-h.mean(2,keepdim=True)).square())
        z=torch.cat((features0,a/(v*norms[...,None]).clamp_min(1e-18).sqrt()),-1)
        rows.append([u.cpu().numpy() for u in (pool(r.square()),v,d,benefit,z)])
    return rows


@torch.no_grad()
def main():
    configure()
    model=base_model(42)
    out=[]
    for role in ("fit","selection"):
        h,b,y,meta=panel(role)
        ids=list(range(0,len(meta),4)) if role=="fit" else list(range(len(meta)))
        for start in range(0,len(ids),20):
            idx=ids[start:start+20]
            v,p,t=h[idx],b[idx],y[idx]
            f=forecast(model,v,p)
            for ref,field in [("B",p),("SimpleRes",f)]:
                for anchor in (0,19):
                    for band,(energy,powers,dots,gains,z) in enumerate(chunks(v,p,field,t,anchor)):
                        n,c,ny,nx=energy.shape
                        frame=pd.DataFrame({"energy":energy.ravel(),"channel":np.tile(np.repeat(["u","v"],32),n),
                              "file":np.repeat([meta[i]["file"] for i in idx],64),
                              "start":np.repeat([meta[i]["start"] for i in idx],64),"patch":np.tile(np.arange(32),n*c)})
                        frame=frame.assign(role=role,ref=ref,anchor=anchor,band=band+1)
                        for j in range(9):
                            frame[f"p{j}"]=powers[...,j].ravel()
                            frame[f"d{j}"]=dots[...,j].ravel()
                        for j in range(z.shape[-1]):
                            frame[f"x{j}"]=z[...,j].ravel()
                        frame["stationary_oracle"]=gains[...,ZERO].ravel()
                        frame["moving_oracle"]=gains.max(-1).ravel()
                        out.append(frame)
    df=pd.concat(out,ignore_index=True)
    rows=[]
    for (ref,anchor,band,ch),part in df.groupby(["ref","anchor","band","channel"]):
        part=part.copy()
        X=part.filter(regex=r"^x\d+$").to_numpy().astype("d")
        d=part.filter(regex=r"^d\d+$").to_numpy()
        v=part.filter(regex=r"^p\d+$").to_numpy().clip(1e-15)
        g=np.clip(d/v,-2,2)
        norm=v.mean(1)
        # Predict signed inner products and energies, then choose offset using only the probe outputs.
        lab=np.concatenate([d/norm[:,None],v/norm[:,None]],1)
        train=part.role.to_numpy()=="fit"
        files=np.random.default_rng(591).permutation(sorted(set(part.file[train])))
        fold=part.file.map({f:i%5 for i,f in enumerate(files)}).fillna(-1).values
        sets=[("train",train,train),("held",train,~train)]+[("held",train&(fold!=i),fold==i) for i in range(5)]
        for label,tr,te in sets:
            pred=fit_ridge(X[tr],lab[tr],norm[tr])(X[te])
            dp,vp=np.split(pred,2,axis=1)
            gp=np.clip(dp/vp.clip(.08),-2,2)
            k=(2*gp*dp-gp**2*vp).argmax(1)
            true_net=2*gp*d[te]-gp**2*v[te]
            frame=part.loc[te,["file","start","patch","channel","role","ref","anchor","band","energy",
                               "stationary_oracle","moving_oracle"]].copy()
            frame["probe"]=label
            frame["stationary_prediction"]=true_net[:,ZERO]
            frame["moving_prediction"]=true_net[np.arange(len(k)),k]
            rows.append(frame)
    result=pd.concat(rows)
    result.to_csv(OUT/"transport-patches.csv.gz",index=False,float_format="%.7g")
    metrics=["energy","stationary_oracle","moving_oracle","stationary_prediction","moving_prediction"]
    scores=result.groupby(["ref","role","probe","anchor","band","file"])[metrics].mean().groupby(level=list(range(5))).mean()
    rates=scores.div(scores.energy,axis=0)*100
    rates.to_csv(OUT/"transport-rates.csv")
    print(rates.loc[("SimpleRes","selection","held")].round(2))


if __name__=="__main__":
    main()
