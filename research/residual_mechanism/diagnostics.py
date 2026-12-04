"""Offline oracle and whole-file cross-fitted factor probes. No oracle in deployment."""
import numpy as np
import pandas as pd
import torch
from .common import OUT, panel, base_model, forecast, configure

LAGS=np.arange(-2.,2.01,.25)


def shift(x,lag):
    t=torch.arange(20,device=x.device)+float(lag)
    i=t.floor().long()
    a=(t-i).view(1,1,20,1,1)
    return (1-a)*x.index_select(2,i.clamp(0,19))+a*x.index_select(2,(i+1).clamp(0,19))


def pool(z):
    n,c,t,h,w=z.shape
    return z.reshape(n,c,t,4,8,8,8).mean((2,4,6))


def center(x):
    return x-x.mean(2,keepdim=True)


def features(h,b,f):
    hc,bc,fc=map(center,(h,b,f))
    def rms(x):
        return (pool(x.square())+1e-14).sqrt()
    def corr(x,y):
        return pool(x*y)/(rms(x)*rms(y))
    values=[pool(h),pool(b),pool(f-h),rms(hc).log(),rms(bc).log(),rms(fc).log(),
            rms(h.diff(dim=2)).log(),rms(f.diff(dim=2)).log(),rms(f-b).log(),
            rms(h[:,:,-1:]-f[:,:,:1]).log(),corr(hc,fc),corr(hc.flip(2),fc),
            corr(fc[:,:,1:],fc[:,:,:-1]),corr(hc[:,:,1:],hc[:,:,:-1])]
    return torch.stack(values,-1)


def geometry(h,b,y,f):
    x= center(y)
    r=y-f
    e=pool(r.square())
    c=pool(r.mean(2,keepdim=True).square())
    y2=pool(x.square())
    f0=center(f)
    # Each pair of scalars below gives exact squared error for any gain on a shifted field.
    vv,vy=[],[]
    for lag in LAGS:
        v=center(shift(f,lag))
        vv.append(pool(v.square()))
        vy.append(pool(v*x))
    vv=torch.stack(vv,-1)
    vy=torch.stack(vy,-1)
    g=(vy/vv.clamp_min(1e-15)).clamp(0,3)
    fixed=y2[...,None]+vv-2*vy
    joint=y2[...,None]+g.square()*vv-2*g*vy
    k=joint.argmin(-1,keepdim=True)
    k0=len(LAGS)//2
    amp=g[...,k0]
    # A future-only RMS match diagnoses direction versus missing fluctuation power.
    power=(y2/vv[...,k0].clamp_min(1e-15)).sqrt()
    power_loss=y2+power.square()*vv[...,k0]-2*power*vy[...,k0]
    dr = r.diff(dim=2)
    scalar=[e,c,y2,fixed[...,k0],joint[...,k0],fixed.min(-1).values,joint.min(-1).values,
            power_loss,amp,(fixed.argmin(-1)-k0)*.25,(k.squeeze(-1)-k0)*.25,
            g.gather(-1,k).squeeze(-1),pool(dr.square()),vv[...,k0],vy[...,k0]]
    return [v.cpu().numpy() for v in (torch.stack(scalar,-1),features(h,b,f),vv,vy)]


COLUMNS=["total","common","target_fluct","raw_fluct_error","gain_oracle","shift_oracle",
         "joint_oracle","future_rms_match","gain","shift","joint_shift","joint_gain",
         "residual_diff","forecast_power","covariance"]


def fit_ridge(x,y,w):
    mu=x.mean(0)
    sd=x.std(0).clip(1e-5)
    def design(a):
        v=np.clip((a-mu)/sd,-6,6)
        return np.column_stack([np.ones(len(v)),v,v*v])
    z=design(x)
    w=w/np.maximum(w.mean(),1e-15)
    normal=(z*w[:,None]).T@z
    penalty=np.eye(len(normal))*(len(z)*.01)
    penalty[0,0]=0
    coef=np.linalg.solve(normal+penalty,(z*w[:,None]).T@y)
    return lambda a:design(a)@coef


def analyze(tag, arrays, meta):
    stats,feat,vv,vy=[np.concatenate(a).astype(np.float64) for a in zip(*arrays)]
    n,c,ny,nx,_=feat.shape
    df=pd.DataFrame(stats.reshape(-1,len(COLUMNS)),columns=COLUMNS)
    for key in ("file","start","group","aoa","role"):
        df[key]=np.repeat([r[key] for r in meta],c*ny*nx)
    df["reference"]=tag
    df["channel"]=np.tile(np.repeat(["u","v"],ny*nx),n)
    df["patch"]=np.tile(np.arange(ny*nx),n*c)
    x=feat.reshape(len(df),-1)
    vv,vy=[a.reshape(len(df),len(LAGS)) for a in (vv,vy)]
    weights=df.forecast_power.to_numpy()
    train=df.role.to_numpy()=="fit"
    rng=np.random.default_rng(591)
    folds={f:i%5 for i,f in enumerate(rng.permutation(sorted(set(df.file[train]))))}
    fold=df.file.map(folds).fillna(-1).astype(int).values
    keys=["gain","shift","joint_gain","joint_shift"]
    target=df[keys].to_numpy()
    # Separate velocity components; selection trajectories are never used to fit the probes.
    for op in ("oof","insample"):
        pred=np.full_like(target,np.nan)
        sets=[(train,~train)]+[(train&(fold!=k),fold==k) for k in range(5)] if op=="oof" else [(train,train)]
        for tr,te in sets:
            for ch in ("u","v"):
                use=(df.channel==ch).values
                get=te&use
                pred[get]=fit_ridge(x[tr&use],target[tr&use],weights[tr&use])(x[get])
        for label,amplitude,lag in [
            ("gain",pred[:,0],np.zeros(len(df))),("shift",np.ones(len(df)),pred[:,1]),
            ("joint",pred[:,2],pred[:,3])]:
            # Snap predicted lag to same grid as the oracle, without reading a future field.
            idx=np.rint((np.nan_to_num(lag).clip(-2,2)+2)*4).astype(int)
            ii=np.arange(len(idx))
            g=amplitude.clip(0,3)
            loss=df.target_fluct+g*g*vv[ii,idx]-2*g*vy[ii,idx]
            df[f"{label}_{op}"]=loss.where(np.isfinite(pred[:,0]))
    df.to_csv(OUT/f"patch-{tag}.csv.gz",index=False,float_format="%.8g")
    return df


@torch.no_grad()
def main():
    configure()
    model=base_model(42)
    arrays={"B":[],"SimpleRes":[]}
    records=[]
    for role in ("fit","selection"):
        h,b,y,meta=panel(role)
        # Evenly spaced train origins retain all 41 physical trajectories.
        ids=list(range(0,len(meta),4)) if role=="fit" else list(range(len(meta)))
        for start in range(0,len(ids),16):
            ix=ids[start:start+16]
            a,p,t=h[ix],b[ix],y[ix]
            f=forecast(model,a,p)
            for key,field in [("B",p),("SimpleRes",f)]:
                arrays[key].append(geometry(a,p,t,field))
            records.extend(dict(meta[i],role=role) for i in ix)
    df=pd.concat([analyze(key,arr,records) for key,arr in arrays.items()])
    fields=["total","common","target_fluct","forecast_power","raw_fluct_error","residual_diff",
            "gain_oracle","shift_oracle","joint_oracle","future_rms_match"]+[a+"_"+b for a in ("gain","shift","joint") for b in ("oof","insample")]
    by=df.groupby(["reference","role","file"])[fields].mean()
    by.to_csv(OUT/"probe-tracks.csv")
    avg=by.groupby(level=[0,1]).mean()
    avg.iloc[:,:6].to_csv(OUT/"probe-levels.csv")
    gains=100*avg.iloc[:,6:].apply(lambda col:(avg.raw_fluct_error-col)/avg.total)
    gains.to_csv(OUT/"probe-gain.csv")
    print(gains[["gain_oracle","shift_oracle","joint_oracle","future_rms_match","gain_oof","shift_oof","joint_oof"]].round(2))


if __name__=="__main__":
    main()
