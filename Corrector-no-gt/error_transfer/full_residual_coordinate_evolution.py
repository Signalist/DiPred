"""Can ordered motion in a reproducible early-error subspace identify its future signed state?"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from .data import Episodes, ROOT
from .full_residual_motion_state import Dense
from .full_residual_predictive_coordinates import CoordinateSystem, TAG as COORDINATES
from .full_residual_smoother import Bank
from .full_residual_smoother_scores import calibrated
from .full_residual_train import atomic_save
from wake_audit.evaluate import configure


TAG = "full_residual_coordinate_evolution"
GAPS = tuple(sorted({0,5,10,30} | set(range(20,181,20))))
STARTS = (0,2,4,6,8,10)
ARMS = ("coupled","independent","unordered")


def geometry():
    load=lambda s:torch.load(ROOT/"weights"/f"{COORDINATES}_s{s}.pt",map_location="cpu")
    a,b=load(42),load(7)
    out=[]
    for side,key in (("later_velocity","release"),("early_error","extract")):
        z=[m[key].double().T if side=="later_velocity" else m[key].double() for m in (a,b)]
        for r in (1,4,16,64):
            bases=[torch.linalg.qr(v[:,:r])[0] for v in z]
            s=torch.linalg.svdvals(bases[0].T@bases[1])
            out.append(dict(side=side,rank=r,mean_squared_principal_cosine=float(s.square().mean()),
                            minimum_principal_cosine=float(s.min())))
    return out


def encode_dense(ds,cs):
    arrays=[]
    for i in range(len(ds.rows)):
        v=ds.v[i,:ds.length[i]].transpose(0,1)
        a=v.unfold(1,10,1).permute(1,0,4,2,3)
        arrays.append(torch.cat([cs.encode(z)@cs.extract[:,:16] for z in a.split(128)]))
    return arrays


def inputs(z,mode):
    if mode=="unordered":
        order=z.square().sum(-1).argsort(1)
        z=z.gather(1,order[:,:,None].expand_as(z))
    return z.flatten(1)


def solve(x,y):
    xx=x.T@x
    reg=.035*(xx.diagonal()+.001*xx.diagonal().mean()).clamp_min(1e-18)
    return torch.linalg.solve(xx+reg.diag(),x.T@y)


def fit(ds,arrays,rank):
    train=ds.train
    count={r:sum(ds.rows[i]["re"]==r for i in train) for r in {ds.rows[i]["re"] for i in train}}
    xs,ys=[],[]
    common_length=20+max(GAPS)+10
    gaps=torch.tensor(GAPS,device="cuda")
    for i in train:
        s=torch.arange(0,ds.length[i]-common_length+1,3,device="cuda")
        a=arrays[i][:,:rank]
        x=a[s[:,None]+torch.tensor(STARTS,device="cuda")]
        units=(x.square().mean((1,2))).clamp_min(1e-5).sqrt()
        # Equalize files within source condition and emphasize fluctuations in the physical prefix.
        w=(len(s)*count[ds.rows[i]["re"]])**-.5/units
        xs.append(x*w[:,None,None])
        ys.append(a[s[:,None]+20+gaps]*w[:,None,None])
    x=torch.cat(xs).double()
    y=torch.cat(ys).double()
    weights={}
    for mode in ARMS:
        if mode=="independent":
            weights[mode]=torch.stack([solve(x[:,:,k],y[:,:,k]) for k in range(rank)]).float()
        else:
            weights[mode]=solve(inputs(x,mode),y.flatten(1)).unflatten(-1,(len(GAPS),rank)).float()
    return weights


def predict(z,gap,weights,mode):
    i=GAPS.index(gap)
    if mode=="independent":
        return torch.einsum("btk,kt->bk",z,weights[mode][:,:,i])
    return inputs(z,mode)@weights[mode][:,i]


def physical(ds,arrays,w,rank):
    records=[]
    for i,info in enumerate(ds.rows):
        s=torch.as_tensor(np.linspace(0,ds.length[i]-210,24).astype(int),device="cuda")
        a=arrays[i][:,:rank]
        x=a[s[:,None]+torch.tensor(STARTS,device="cuda")]
        for gap in GAPS:
            y=a[s+20+gap]
            for mode in ARMS:
                q=predict(x,gap,w,mode)
                vals=torch.stack([v.square().mean(1) for v in (y,y-q)],1)
                for start,v in zip(s.tolist(),vals.tolist()):
                    records.append(dict(rank=rank,file=info["file"],condition=info["re"],origin=start,
                                        role="held" if ds.held[i] else "fit",arm=mode,gap=gap,ref=v[0],mse=v[1]))
    return pd.DataFrame(records)


def messages(bank,cs,rank,w):
    rows=[]
    def encode(v):
        return torch.stack([cs.encode(v[:,:,s:s+10])@cs.extract[:,:rank] for s in STARTS],1)
    for role,table in (("fit",cs.cal),("held",cs.held)):
        for _,part in table.groupby("file"):
            idx=torch.tensor(part.index.values,device="cuda")
            x=bank.issued[idx,0]
            prefix=encode(x)
            history=bank.truth[idx].transpose(1,2).flatten(2,3)
            for window in range(2,11):
                j=window-1
                p,b,y=bank.issued[idx,window],bank.raw[idx,window],bank.truth[idx,window]
                issued=cs.encode(p[:,:,:10])@cs.extract[:,:rank]
                actual=cs.encode(y[:,:,:10])@cs.extract[:,:rank]
                late=cs.encode(y[:,:,10:]-p[:,:,10:])
                direct=cs.release[:rank]
                base=[cs.encode(p[:,:,10:]),cs.encode(b[:,:,10:]),-issued@direct]
                views={"initial":(prefix,20*j),"issued":(encode(bank.issued[idx,j]),0)}
                for gap in (0,5,10,20):
                    end=20*window-gap
                    views[f"measured_{gap}"]=(encode(history[:,:,end-20:end]),gap)
                for source,(z,gap) in views.items():
                    for mode in ARMS:
                        q=predict(z,gap,w,mode)
                        est=q-issued
                        field=torch.stack(base+[est@direct,late],1).double()
                        gram=field@field.mT/(2*20*16*32)
                        agree=((actual-issued)*est>0).float().mean(1)
                        for info,m,sg,err in zip(part.itertuples(),gram.cpu().numpy(),agree.tolist(),bank.mse[idx,j].tolist()):
                            item=dict(file=info.file,condition=info.condition,origin=info.origin,window=window,
                                      role=role,rank=rank,source=source,arm=mode,agree=sg,mse=err)
                            item.update({f"g{i}{k}":m[i,k] for i in range(5) for k in range(i,5)})
                            rows.append(item)
    d=pd.DataFrame(rows)
    scores=[];coef={}
    for key,part in d.groupby(["source","arm",d.window.clip(upper=4)]):
        g=np.empty((len(part),5,5))
        for i in range(5):
            for k in range(i,5):
                g[:,i,k]=g[:,k,i]=part[f"g{i}{k}"]
        fit=part[part.role=="fit"]
        wt=1/(fit.groupby("condition").file.transform("nunique")*fit.groupby("file").file.transform("size"))
        before,after=calibrated(np.average(g[part.role=="fit"],axis=0,weights=wt))
        def benefit(v):
            return 2*g[:,:-1,-1]@v-np.einsum("i,nij,j->n",v,g[:,:-1,:-1],v)
        coef[key]=(before,after)
        scores.append(part.assign(increment=benefit(after)-benefit(before)))
    return pd.concat(scores,ignore_index=True),coef


def summary(d,keys,values):
    re=d.groupby(keys+["condition","file"])[values].mean().groupby(keys+["condition"]).mean()
    eq=re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
    return pd.concat((re,eq)).reset_index()


@torch.inference_mode()
def main(seeds):
    ds=Dense(Episodes("dipred","fit"))
    bank=Bank()
    root=ROOT/"results"
    (root/(TAG+"_geometry.json")).write_text(json.dumps(geometry(),indent=2)+"\n")
    for seed in seeds:
        cs=CoordinateSystem(bank,seed)
        # Sparse operators fitted in an earlier run can change signs upon an SVD replay.
        # Use the exact saved orientation for physical states and release fields.
        archive=torch.load(ROOT/"weights"/f"{COORDINATES}_s{seed}.pt",map_location="cuda")
        cs.extract,cs.release=archive["extract"],archive["release"]
        arrays=encode_dense(ds,cs)
        curves,rows,all_w=[],[],{}
        for rank in (4,16):
            w=fit(ds,arrays,rank)
            curves.append(physical(ds,arrays,w,rank))
            r,coef=messages(bank,cs,rank,w)
            rows.append(r)
            all_w[rank]=({k:v.cpu() for k,v in w.items()},coef)
        tag=f"{TAG}_s{seed}"
        raw=pd.concat(curves,ignore_index=True)
        raw.to_csv(root/(tag+"_physical.csv.gz"),index=False)
        q=summary(raw,["role","arm","rank","gap"],["ref","mse"])
        q=q.assign(skill_pct=100*(1-q.mse/q.ref))
        q.to_csv(root/(tag+"_physical_summary.csv"),index=False)
        d=pd.concat(rows,ignore_index=True)
        d.to_csv(root/(tag+"_records.csv.gz"),index=False)
        ss=[]
        for period,sub in (("21-200",d),("W2",d[d.window==2]),("W5",d[d.window==5]),("161-200",d[d.window>=9])):
            s=summary(sub,["role","rank","source","arm"],["mse","increment","agree"])
            ss.append(s.assign(period=period,increment_pct=100*s.increment/s.mse))
        out=pd.concat(ss,ignore_index=True)
        out.to_csv(root/(tag+"_summary.csv"),index=False)
        atomic_save(all_w,ROOT/"weights"/(tag+".pt"))
        print(seed,out.query('role=="held" and condition=="equal_Re" and period=="21-200" and arm=="coupled"').pivot(
              index="source",columns="rank",values="increment_pct").round(3).to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,nargs="+",default=[42,7])
    args=p.parse_args()
    configure("cuda")
    main(args.seeds)
