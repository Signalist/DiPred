"""Compare independently fitted predictive subspaces on identical measured early-state inputs."""
import numpy as np
import pandas as pd
import torch

from .data import ROOT
from .full_residual_predictive_coordinates import CoordinateSystem, TAG as COORDINATES
from .full_residual_smoother import Bank
from .full_residual_train import atomic_save
from wake_audit.evaluate import configure


TAG = "full_residual_coordinate_agreement"


def shape_profile(cs,weights):
    rows=[]
    for seed,ck in weights.items():
        for side in ("early","late"):
            coord=ck["extract"] if side=="early" else ck["release"].T
            axes=torch.linalg.qr(coord[:,:4].double())[0].T.reshape(4,2,4,6,12)
            spatial=cs.y.double().T@axes@cs.x.double()
            modes=torch.einsum("kt,nckyx->nctyx",cs.t.double(),spatial)
            energy=modes.square().sum(0)
            for name,profile in (("time",energy.sum((0,2,3))),("column",energy.sum((0,1,2))),
                                 ("row",energy.sum((0,1,3))),("velocity",energy.sum((1,2,3))),
                                 ("time_cosine",axes.square().sum((0,1,3,4)))):
                for i,v in enumerate((profile/profile.sum()).tolist()):
                    rows.append(dict(seed=seed,side=side,dimension=name,index=i,energy_fraction=v))
    return pd.DataFrame(rows)


def compare(bank,cs,weights,rank):
    # No sequence with either of the two operator-fit origin seeds is used to align their axes.
    hold=bank.held[bank.held.origin_seed.isin([113,971])]
    train=bank.fit[bank.fit.origin_seed==113]
    pairs=[]
    for role,table in (("align_fit",train),("held",hold)):
        for _,part in table.groupby(["file","origin_seed"]):
            part=part.sort_values("origin")
            idx=torch.tensor(part.index.values,device="cuda")
            for w in range(2,11):
                e=bank.truth[idx,w]-bank.issued[idx,w]
                z=cs.encode(e[:,:,:10])/cs.unit[idx,None]
                a,b=[z@weights[s]["extract"][:,:rank] for s in (42,7)]
                for i,r in enumerate(part.itertuples()):
                    pairs.append((dict(role=role,file=r.file,condition=r.condition,origin=r.origin,
                                       origin_seed=r.origin_seed,window=w,rank=rank),a[i],b[i],a[(i+2)%len(a)]))
    d=pd.DataFrame([p[0] for p in pairs])
    a,b,other=[torch.stack([p[k] for p in pairs]).double() for k in (1,2,3)]
    fit=d[d.role=="align_fit"]
    f=torch.tensor(fit.index.values,device="cuda")
    w=1/(fit.groupby("condition").file.transform("nunique")*fit.groupby("file").file.transform("size"))
    wt=torch.tensor(w.values,device="cuda")
    gram=a[f].T@(wt[:,None]*a[f])
    align=torch.linalg.solve(gram+1e-6*gram.diagonal().mean()*torch.eye(rank,device="cuda"),a[f].T@(wt[:,None]*b[f]))
    rows=[]
    for arm,src in (("matched",a),("other_origin",other)):
        pred=src@align
        va,vb=src@weights[42]["release"][:rank].double(),b@weights[7]["release"][:rank].double()
        rows.append(d.assign(arm=arm,error=(pred-b).square().mean(1).cpu().numpy(),ref=b.square().mean(1).cpu().numpy(),
                             sign=(pred*b>0).double().mean(1).cpu().numpy(),dot=(va*vb).mean(1).cpu().numpy(),
                             pa=va.square().mean(1).cpu().numpy(),pb=vb.square().mean(1).cpu().numpy()))
    return pd.concat(rows,ignore_index=True),align.cpu()


@torch.inference_mode()
def main():
    bank=Bank()
    cs=CoordinateSystem(bank,42)
    weights={s:torch.load(ROOT/"weights"/f"{COORDINATES}_s{s}.pt",map_location="cuda") for s in (42,7)}
    shape_profile(cs,weights).to_csv(ROOT/"results"/(TAG+"_profile.csv"),index=False)
    rows,align=[],{}
    for rank in (1,4,16,64):
        d,align[rank]=compare(bank,cs,weights,rank)
        rows.append(d)
    d=pd.concat(rows,ignore_index=True)
    d.to_csv(ROOT/"results"/(TAG+"_records.csv.gz"),index=False)
    keys=["role","arm","rank"]
    vals=["error","ref","sign","dot","pa","pb"]
    re=d.groupby(keys+["condition","file"])[vals].mean().groupby(keys+["condition"]).mean()
    avg=re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
    s=pd.concat((re,avg)).reset_index()
    s=s.assign(mapping_skill_pct=100*(1-s.error/s.ref),physical_field_cosine=s["dot"]/np.sqrt(s.pa*s.pb))
    s.to_csv(ROOT/"results"/(TAG+"_summary.csv"),index=False)
    atomic_save(align,ROOT/"weights"/(TAG+".pt"))
    print(s.query('role=="held" and condition=="equal_Re"')[["arm","rank","mapping_skill_pct","sign","physical_field_cosine"]].round(3).to_string(index=False),flush=True)


if __name__=="__main__":
    configure("cuda")
    main()
