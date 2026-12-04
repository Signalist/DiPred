"""Offline conditional mean drift on a fixed native path, separate raw and leftover error."""
import numpy as np
import pandas as pd
import torch
from .data import get,LONG
from ..common import base_model,configure,forecast


@torch.no_grad()
def moments(role,spec):
    h,b,y,meta=get(role)
    m=pd.DataFrame(meta)
    hmean=h.mean(2)
    same=[]; foreign=[]
    for i,r in m.iterrows():
        own=m[(m.file==r.file)&(m.start!=r.start)]
        same.append((own.start-r.start).abs().idxmax())
        others=m[(m.file!=r.file)&(m.group==r.group)]
        foreign.append(-1 if others.empty else (others.start-r.start).abs().idxmin())
    out=[]
    for ix in np.array_split(np.arange(len(m)),max(1,len(m)//8)):
        x,p,t=(v[ix].cuda() for v in (h,b,y))
        hist=torch.cat((x[:,None],p[:,:-1]),1)
        f=forecast(spec,hist.flatten(0,1),p.flatten(0,1)).reshape_as(p)
        for ref,field in [("B",p),("SimpleRes",f)]:
            err=t-field
            avg=err.mean(3)
            pred=field.mean(3)
            for tag,anc in [("initial",x.mean(2)[:,None]),("recent",hist.mean(3)),
                            ("other_origin",hmean[np.array(same)[ix]].cuda()[:,None]),
                            ("other_file",hmean[np.array(foreign)[ix]].cuda()[:,None])]:
                d=anc-pred
                mean=lambda a:a.mean((-1,-2))
                vals=torch.stack([mean(err.square()).mean(3),mean(avg.square()),
                                  mean(d.square()),mean(avg*d)],-1).cpu().numpy()
                frame=pd.DataFrame(vals.reshape(-1,4),columns=["base","common","power","dot"])
                frame["block"]=np.tile(np.repeat(np.arange(1,11),2),len(ix))
                frame["channel"]=np.tile(["u","v"],10*len(ix))
                for key in ("file","group","start"):
                    frame[key]=np.repeat(m[key].to_numpy()[ix],20)
                if tag=="other_file":
                    frame=frame[np.repeat(np.array(foreign)[ix]>=0,20)]
                out.append(frame.assign(role=role,reference=ref,anchor=tag))
    return pd.concat(out)


def main():
    configure()
    spec=base_model(42)
    df=pd.concat([moments(r,spec) for r in ("fit","selection")],ignore_index=True)
    keys=["reference","anchor","block","channel"]
    source=df.role=="fit"
    folds={k:i%5 for i,k in enumerate(np.random.default_rng(708).permutation(df.file[source].unique()))}
    fold=df.file.map(folds)
    def transfer(train,target,metric):
        den=df[train].groupby(keys)[["dot","power"]].sum()
        g=den["dot"]/den.power
        a=df[target].join(g.rename("gain"),on=keys)
        df.loc[target,metric]=2*a.gain*a["dot"]-a.gain**2*a.power
    df["oracle"]=df["dot"]**2/df.power.clip(lower=1e-20)
    transfer(source,~source,"held")
    transfer(source,source,"fitted")
    for k in range(5): transfer(source&(fold!=k),fold==k,"held")
    for g in df.group[source].unique():
        transfer(source&(df.group!=g),source&(df.group==g),"held_group")
    df.to_csv(LONG/"drift-moments.csv.gz",index=False)
    cols=["base","common","oracle","fitted","held","held_group"]
    files=df.groupby(["role"]+keys+["file"])[cols].mean().reset_index()
    by=files.groupby(["role"]+keys)[cols].mean()
    by.to_csv(LONG/"drift-blocks.csv")
    avg=files.groupby(["role","reference","anchor","file"])[cols].mean().groupby(level=[0,1,2]).mean()
    print((100*avg.div(avg.base,axis=0)).round(2).to_string())
    (100*avg.div(avg.base,axis=0)).to_csv(LONG/"drift-rates.csv")


if __name__=="__main__": main()
