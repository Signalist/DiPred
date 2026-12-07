"""Pair the free residual with the old actual zero-DiPred release and calibrated controls."""
import pandas as pd
from acquire_poitiers import sha_file,write
from calibrated_centers import STATE,TRANSFER
from fit_calibrated_free import OUT as FIT,ROOT
from score_coverage import compare
from run_innovations import read_json

OUT=ROOT/"release_controls"
OLD={"sim_validation":STATE/"motion_query/physical_leads.csv.gz","new_forcing":TRANSFER/"physical_leads.csv.gz"}


def main():
    OUT.mkdir(exist_ok=True)
    source=FIT/"physical_leads.csv.gz"
    assert read_json(FIT/"receipt.json")["products"][source.name]==sha_file(source)
    raw=pd.read_csv(source).query("checkpoint==640 & arm=='free_field'")
    keys=["domain","file","origin","member","boundary","rate","lead"]
    p=raw.groupby(["role",*keys],as_index=False).mse.mean().assign(label="free")
    m=pd.read_csv(ROOT/"diagnostic/references.csv.gz",low_memory=False).query("view=='full'")
    t=m.drop_duplicates(["role","file","origin","member","rate"])[["role","file","origin","member","rate","motion","forcing"]]
    p=p.merge(t,validate="many_to_one")
    comparisons=[]
    for role,path in OLD.items():
        old=pd.read_csv(path,low_memory=False).query("arm=='motion_zero_native'")
        if role=="sim_validation":
            old=old[old.panel.eq("source_held")]
        old=old.groupby(keys,as_index=False).mse.mean().rename(columns={"mse":"old_strict"})
        q=p[p.role.eq(role)].merge(old,on=keys,validate="one_to_one")
        assert len(q)==len(p[p.role.eq(role)])==len(old), (role,len(q),len(old))
        observations=q.assign(clock=q.rate)
        common=observations[(observations.rate.eq(1)&observations.lead.mod(2).eq(0)) | (observations.rate.eq(2)&observations.lead.le(10))]
        for view,v in (("complete",observations),("common",common)):
            for condition,block in [("overall",v),*list(v.groupby("motion")),*list(v.groupby("forcing"))]:
                projected=pd.concat([block,block.assign(mse=block.old_strict,label="released_strict")],ignore_index=True)
                rows=compare(projected,"mse","free","released_strict")
                comparisons.extend(dict(role=role,view=view,condition=condition,**r) for r in rows if r["domain"]!="macro")
    output=pd.DataFrame(comparisons)
    output.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),fits=sha_file(FIT/"receipt.json"),previous={k:sha_file(v) for k,v in OLD.items()},
          table=sha_file(OUT/"paired.csv"),new_native_denoises=0))
    print(output.query("condition=='overall' & rate==0")[[ "role","view","files","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
