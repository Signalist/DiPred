"""Compare direct velocity estimates with early-state messages on each actual strong forecast history."""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import ROOT
from .full_residual_motion_state import MotionState, path
from .full_residual_smoother import Bank
from .full_residual_smoother_scores import calibrated
from .full_residual_train import atomic_save
from wake_audit.evaluate import configure


TAG = "full_residual_motion_messages"
OFFSETS = tuple((y,x) for y in (-1,0,1) for x in (-3,0,3))


def stencil(field):
    n,c,t,h,w = field.shape
    z = F.pad(field.flatten(1,2), (3,3,1,1))
    return torch.cat([z[:,:,1+y:1+y+h,3+x:3+x+w] for y,x in OFFSETS],1)


def fit_operator(bank):
    # Direct measured early and late errors on the same issued trajectory, fit only on source Re.
    moments = {}
    freq = bank.fit.groupby("condition").file.transform("size")
    for j in range(10):
        stage = min(j,3)
        for ids in np.array_split(bank.fit.index,32):
            idx = torch.as_tensor(ids.values,device="cuda")
            e = bank.truth[idx,j+1]-bank.issued[idx,j+1]
            features = torch.cat((stencil(e[:,:,:10]),e[:,:,10:].flatten(1,2)),1).flatten(2).double()
            w = torch.tensor(1/freq.loc[ids].values,device="cuda")
            g = ((features@features.mT)*w[:,None,None]).sum(0)
            if stage in moments:
                moments[stage] += g
            else:
                moments[stage] = g
    coeff = {}
    for stage,g in moments.items():
        n = g.size(0)-20
        for name in ("space","point"):
            ids = torch.arange(n,device=g.device) if name=="space" else torch.arange(80,100,device=g.device)
            xx = g[ids][:,ids]
            d = xx.diagonal()
            w = torch.linalg.solve(xx+(.035*d+.0001*d.mean()+1e-16).diag(),g[ids,n:])
            kernel = torch.zeros(20,20,3,7,dtype=torch.float32,device=g.device)
            for i,(y,x) in enumerate(OFFSETS):
                if name=="space":
                    kernel[:,:,1+y,3+x] = w[20*i:20*(i+1)].T
                elif (y,x)==(0,0):
                    kernel[:,:,1,3] = w.T
            coeff[name,stage] = kernel
    atomic_save({k:v.cpu() for k,v in coeff.items()},ROOT/"weights"/(TAG+"_operator.pt"))
    return coeff


def estimate(bank,coeff,model,view,seed):
    records, grams = [], []
    for role,table in (("fit",bank.new),("held",bank.held)):
        for offset in range(0,len(table),16):
            part = table.iloc[offset:offset+16]
            idx = torch.tensor(part.index.values,device="cuda")
            x = bank.issued[idx,0]
            mu = x.mean(2,keepdim=True)
            for j in range(10):
                h,p,b,y = bank.issued[idx,j],bank.issued[idx,j+1],bank.raw[idx,j+1],bank.truth[idx,j+1]
                orig = torch.full((len(x),),20*j,device="cuda")
                recent = torch.zeros_like(orig)
                early, late = p[:,:,:10], p[:,:,10:]
                zero = mu.expand_as(early)
                def push(err,kind="space"):
                    return F.conv2d(err.flatten(1,2),coeff[kind,min(j,3)],padding=(1,3)).unflatten(1,(2,10))
                base = [b[:,:,10:]-late,late-mu,push(zero-early),push(h.mean(2,keepdim=True)-early)]
                target = y[:,:,10:]-late
                states = {"initial":(x,orig,None), "issued":(h,recent,None),
                          "measured_prefix":(bank.truth[idx,j],recent,None)}
                if view=="moving":
                    states["fixed_locations"] = (x,orig,"zero")
                    states["opposite_shift"] = (x,orig,"reverse")
                for source,(ctx,gap,mode) in states.items():
                    q,_ = model(ctx,gap,mode)
                    late_est,_ = model(ctx,gap+10,mode)
                    direct = late_est-late
                    for methods,baseline,cand in (("direct",base,direct),
                                                  ("early_space",base,push(q-early)),
                                                  ("early_point",base,push(q-early,"point")),
                                                  ("after_direct",base+[direct],push(q-early)),
                                                  ("true_after_direct",base+[direct],push(y[:,:,:10]-early))):
                        terms = torch.stack(baseline+[cand,target],1).double()
                        mean = terms.mean(3,keepdim=True)
                        for kind,z in (("wave",terms-mean),("mean",mean)):
                            flat=z.flatten(2)
                            gram=(flat@flat.mT)*(.5/flat.size(2))
                            for row,m,err in zip(part.itertuples(),gram.cpu().numpy(),bank.mse[idx,j].tolist()):
                                records.append(dict(role=role,file=row.file,origin=row.origin,origin_seed=row.origin_seed,
                                                    condition=row.condition,window=j+1,stage=min(j,3),source=source,
                                                    method=methods,component=kind,mse=err))
                                grams.append(m)
    d = pd.DataFrame(records)
    rows, weights = [], {}
    for key, part in d.groupby(["source","method","component","stage"]):
        g = np.stack([grams[i] for i in part.index])
        fit = part[part.role=="fit"]
        w = 1 / (fit.groupby("condition").file.transform("nunique")*fit.groupby("file").file.transform("size"))
        moment = np.average(g[part.role=="fit"],axis=0,weights=w)
        before,after = calibrated(moment)
        def benefit(w):
            return 2*g[:,:-1,-1]@w-np.einsum("i,nij,j->n",w,g[:,:-1,:-1],w)
        a,b = benefit(before),benefit(after)
        rows.append(part.assign(base=a,gain=b,increment=b-a))
        weights[key] = (before,after)
    return pd.concat(rows,ignore_index=True), weights


def summarize(d):
    keys = ["role","source","method","component"]
    values = ["base","gain","increment","mse"]
    panels = (("W1",d[d.window==1]),("W2",d[d.window==2]),("W5",d[d.window==5]),
              ("161-200",d[d.window>=9]),("21-200",d[d.window>=2]))
    out = []
    for label,part in panels:
        re = part.groupby(keys+["condition","file"])[values].mean().groupby(keys+["condition"]).mean()
        eq = re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
        s = pd.concat((re,eq)).reset_index()
        out.append(s.assign(period=label,increment_pct=100*s.increment/s.mse,gain_pct=100*s.gain/s.mse))
    return pd.concat(out,ignore_index=True)


@torch.inference_mode()
def main(seeds,views):
    bank = Bank()
    coeff = fit_operator(bank)
    for seed in seeds:
        for view in views:
            model = MotionState(view).cuda().eval()
            model.load_state_dict(torch.load(path(view,seed),map_location="cuda")["model"])
            d,w = estimate(bank,coeff,model,view,seed)
            s = summarize(d)
            tag = f"{TAG}_{view}_{seed}"
            dest = ROOT/"results"
            d.to_csv(dest/(tag+"_records.csv.gz"),index=False)
            s.to_csv(dest/(tag+"_summary.csv"),index=False)
            atomic_save(w,ROOT/"weights"/(tag+".pt"))
            print(seed,view,s.query('period=="21-200" and condition=="equal_Re" and role=="held"').groupby(
                      ["source","method"]).increment_pct.sum().unstack().round(3).to_string(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    parser.add_argument("--views",nargs="+",default=["moving","fixed"])
    args=parser.parse_args()
    configure("cuda")
    main(args.seeds,args.views)
