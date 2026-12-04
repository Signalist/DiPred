"""Reopen all new forecasts, reconcile original arms, score and bootstrap entire trajectories."""
import hashlib
import json
import numpy as np
import pandas as pd
from .common import CACHE,OUT,rows,write_json
from research.causal_amplitude.source import OUT as LAST
KEY=["back","role","file","re"]
PHASE={"all":(1,30),"cold":(1,1),"warm":(2,30),"early":(2,5),"middle":(6,15),
       "late":(16,30),"age_common":(14,30),"span_common":(15,30)}
MET=["mse","A","Q","A_online","Q_online"]

def joint(d):
    keys=[c for c in d.columns if c not in MET+["arm"]]
    seed=d.arm.str.startswith("old_joint_")
    j=d[seed].groupby(keys,as_index=False)[[c for c in MET if c in d]].mean()
    return pd.concat([d.loc[~seed],j.assign(arm="old_joint")],ignore_index=True)

def main():
    frames=[];parts=[];cnt=0;nlead=0;ncomp=0
    for folder in sorted((OUT/"raw").glob("*/*")):
        back=folder.parent.name;role=folder.name
        tickets=pd.read_csv(OUT/f"receipts-{back}-{role}.csv.gz").set_index(["file","window"])
        for row in rows(role):
            file=row["file"]
            ar=np.load(CACHE/"issued"/back/role/(file+".npy"),mmap_mode="r")
            for j,arr in enumerate(ar,1):
                assert hashlib.sha256(arr).hexdigest()==tickets.loc[(file,j)].published
                cnt+=1
            f=pd.read_csv(folder/(file+"-leads.csv.gz"))
            p=pd.read_csv(folder/(file+"-components.csv.gz"))
            nlead+=len(f);ncomp+=len(p)
            assert len(f)==30*f.arm.nunique()*2*20 and len(p)==30*f.arm.nunique()*2*4
            assert not f.isnull().any().any() and not p.isnull().any().any()
            f=joint(f);p=joint(p)
            idx=["window","arm","channel"]
            assert np.allclose(f.groupby(idx).mse.mean(),p.query("component=='total'").set_index(idx).mse.sort_index(),rtol=2e-9)
            pro=p.pivot(index=idx,columns="component",values="mse")
            assert np.allclose(pro.total,pro["mean"]+pro.dynamic,rtol=2e-9)
            for ref,A,Q in [("base_full","A","Q"),("full3","A_online","Q_online")]:
                delta=p.merge(p[p.arm==ref][["window","channel","component","mse"]],on=["window","channel","component"])
                assert (delta.mse_y-delta.mse_x-delta[A]+delta[Q]).abs().max()<2e-12
            frames.append(f.query("window>=2").groupby(["arm","channel","lead"],as_index=False).mse.mean().assign(back=back,role=role,file=file,re=row["re"]))
            for phase,(lo,hi) in PHASE.items():
                out=p[p.window.between(lo,hi)].groupby(["arm","channel","component"],as_index=False)[MET].mean()
                parts.append(out.assign(back=back,role=role,file=file,re=row["re"],phase=phase))
    d=pd.concat(parts,ignore_index=True)
    d.to_csv(OUT/"files.csv.gz",index=False)
    fr=pd.concat(frames,ignore_index=True)
    fr.groupby(["back","role","arm","channel","lead"],as_index=False).mse.mean().to_csv(OUT/"leads.csv",index=False)
    d.groupby(["back","role","phase","arm","component","channel"])[MET].mean().to_csv(OUT/"decomposition.csv")
    d.groupby(["back","role","re","phase","arm","component","channel"])[MET].mean().to_csv(OUT/"conditions.csv.gz")
    files=d.query("component=='total'").groupby(KEY+["phase","arm"],as_index=False).mse.mean()
    mat=files.groupby(["back","role","phase","arm"]).mse.mean().unstack()
    mat.to_csv(OUT/"matrix.csv")
    prior=pd.read_csv(LAST/"matrix.csv").query("phase=='warm'").set_index(["back","role","arm"]).mse
    repeated=0
    for (back,role),s in mat.xs("warm",level="phase").iterrows():
        for arm in ["raw","base_full","old_joint","amp","site","direct_free","full3"]:
            if (back,role,arm) in prior:
                assert abs(s[arm]-prior[back,role,arm])<1e-10
                repeated+=1
    pairs=[]
    for (back,role,phase),g in files.groupby(["back","role","phase"]):
        m=g.pivot(index="file",columns="arm",values="mse")
        ix=np.random.default_rng(2419).integers(0,len(m),(5000,len(m)))
        for ref in ["base_full","full3","source_fixed","single","delayed4","delayed8","spread","span4",
                    "joint_recent","prefix_all","site","support_trained","site_field"]:
            if ref not in m:continue
            y=m[ref].to_numpy()
            for arm in m:
                x=m[arm].to_numpy()
                pc=100*(1-x[ix].mean(1)/y[ix].mean(1))
                lo,hi=np.quantile(pc,[.025,.975])
                pairs.append(dict(back=back,role=role,phase=phase,arm=arm,ref=ref,
                    mse=x.mean(),reference=y.mean(),gain=100*(1-x.mean()/y.mean()),lo=lo,hi=hi,
                    wins=int((x<y).sum()),files=len(x)))
    pd.DataFrame(pairs).to_csv(OUT/"paired.csv.gz",index=False)
    update=[]
    for path in OUT.glob("updates-*.csv.gz"):
        _,back,role=path.name.split(".")[0].split("-")
        u=pd.read_csv(path)
        u["re"]=u.file.map({r["file"]:r["re"] for r in rows(role)})
        for phase,(lo,hi) in PHASE.items():
            if hi<2:continue
            v=u[u.window.between(lo,hi)].groupby(["file","re","arm"]).mean(numeric_only=True)
            update.append(v.reset_index().assign(back=back,role=role,phase=phase))
    pd.concat(update).to_csv(OUT/"update-files.csv.gz",index=False)
    verified=dict(receipts=cnt,raw_lead_rows=nlead,raw_component_rows=ncomp,original_reference_cells=repeated,
                  reconciled_decompositions=True,bootstrap_unit="complete file",outer_trajectories=files.file.nunique())
    write_json(OUT/"audit.json",verified)
    print(verified,flush=True)

if __name__=="__main__":main()
