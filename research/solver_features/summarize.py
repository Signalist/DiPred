import hashlib
import numpy as np
import pandas as pd
from research.update_mechanism.common import OUT as OLD
from .core import OUT,CACHE,rows,write_json

MET=["mse","A","Q","A_online","Q_online"]
PHASE={"all":(1,30),"warm":(2,30),"cold":(1,1),"early":(2,5),"late":(16,30),"common":(14,30)}

def arm_seed(frame):
    label=frame.arm.str.extract(r"^(.*)-(42|7|109)$")
    return frame.assign(arm=label[0].fillna(frame.arm),seed=label[1].fillna(-1).astype(int))

def process(back="dipred"):
    pieces=[];leads=[];count=0;lead_rows=0
    for role in ("dev","test"):
        tickets=pd.read_csv(OUT/f"receipts-{back}-{role}.csv.gz").set_index(["file","window"])
        for row in rows(role):
            name=row["file"];base=OUT/"raw"/back/role
            ar=np.load(CACHE/"issued"/back/role/(name+".npy"),mmap_mode="r")
            for j,arr in enumerate(ar,1):
                assert hashlib.sha256(arr).hexdigest()==tickets.loc[(name,j)].published
                count+=1
            d=pd.read_csv(base/(name+"-component.csv.gz"));l=pd.read_csv(base/(name+"-lead.csv.gz"))
            lead_rows+=len(l)
            id=["window","arm","channel"]
            lm=l.groupby(id).mse.mean().sort_index();cm=d.query("component=='total'").set_index(id).mse.sort_index()
            assert np.allclose(lm,cm,atol=1e-13,rtol=2e-9)
            old=pd.read_csv(OLD/"raw"/back/role/(name+"-components.csv.gz"))
            o=old[old.arm.isin(["base_full","full3","direct_free","recent","spread"])]
            both=d.merge(o,on=id+["component"])
            assert len(both)==len(o) and (both.mse_x-both.mse_y).abs().max()<1e-10
            # Independent fixed-feature reference with the previous source-selected regularization.
            extra=old[old.arm=="joint_recent"].assign(arm="A_locked")
            d=arm_seed(pd.concat([d,extra],ignore_index=True));l=arm_seed(l)
            for ref,a,q in [("full3","A_online","Q_online"),("base_full","A","Q")]:
                matched=d.merge(d[d.arm==ref][["window","channel","component","mse"]],on=["window","channel","component"])
                assert (matched.mse_y-matched.mse_x-matched[a]+matched[q]).abs().max()<2e-12
            meta=dict(file=name,re=row["re"],role=role)
            leads.append(l.groupby(["arm","seed","lead","channel"],as_index=False).mse.mean().assign(**meta))
            for phase,(lo,hi) in PHASE.items():
                pieces.append(d[d.window.between(lo,hi)].groupby(["arm","seed","channel","component"],as_index=False)[MET].mean().assign(phase=phase,**meta))
    d=pd.concat(pieces,ignore_index=True)
    d.to_csv(OUT/"file-seed.csv.gz",index=False)
    f=d.groupby(["role","phase","file","re","channel","component","arm"],as_index=False)[MET].mean()
    f.groupby(["role","phase","re","arm","channel","component"])[MET].mean().to_csv(OUT/"by-condition.csv.gz")
    f.groupby(["role","phase","arm","channel","component"])[MET].mean().to_csv(OUT/"decomposition.csv")
    pd.concat(leads).groupby(["role","arm","channel","lead"]).mse.mean().to_csv(OUT/"leads.csv")
    pairs=[]
    for (role,phase),cohort in f.query("component=='total'").groupby(["role","phase"]):
        mat=cohort.pivot_table(index="file",columns="arm",values="mse")
        ix=np.random.default_rng(2419).integers(0,len(mat),(5000,len(mat)))
        for arm,x in mat.items():
            for ref in ["raw","full3","direct_free","base_full","A","A_locked","B","E","C_fixed","B_fixed",
                        "B_zero","B_scaled","recent","spread","middle"]:
                y=mat[ref].values
                gains=100*(1-x.values[ix].mean(1)/y[ix].mean(1))
                lo,hi=np.quantile(gains,[.025,.975])
                pairs.append(dict(role=role,phase=phase,arm=arm,ref=ref,mse=x.mean(),reference=y.mean(),
                    gain=100*(1-x.mean()/y.mean()),lo=lo,hi=hi,wins=int((x<mat[ref]).sum()),files=len(x)))
    p=pd.DataFrame(pairs);p.to_csv(OUT/"paired.csv.gz",index=False)
    primary=p.query("arm=='C' and phase=='all'")
    advance=bool(primary.query("ref=='full3'").gain.min()>=3 and
        primary.query("ref=='full3'").lo.min()>0 and primary.query("ref in ['B','C_fixed']").gain.min()>0)
    write_json(OUT/"audit.json",dict(back=back,receipts=count,lead_rows=lead_rows,outer_files=f.file.nunique(),
        previous_scores_verified=True,bootstrap="trajectory, after seed loss average",confirm=advance))
    print(primary.query("ref in ['full3','B','C_fixed','base_full','A_locked']").to_string(index=False));print("confirm",advance)

if __name__=="__main__":process()
