"""Compare the new neural extension with the published moving model on identical issues."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_alignment import paired
from kinematics_data import digest
from residual_neural import HERE, OUT, STRONG

KEY=["role","domain","file","member","origin","rate","boundary","lead"]


def main():
    old_path=HERE.parent.parent/"material_innovation"/"replication"/"rates_physical_leads.csv.gz"
    historic=pd.read_csv(old_path,low_memory=False)
    hist=historic[historic.domain.eq("numerical_controlled_cylinder")&
                  historic.window.eq("all_20")&historic.experiment.eq("replication")]
    old=hist.groupby([*KEY,"arm"]).mse.mean().unstack("arm")
    sizes=hist[hist.arm.eq("native_material")].groupby(KEY).seed.nunique()
    assert sizes.eq(3).all()
    out=OUT/"42"
    variants={"initial":out/"physical_leads.csv.gz","plain":HERE/"lead_balance"/"plain"/"physical_leads.csv.gz",
              "balanced":HERE/"lead_balance"/"balanced"/"physical_leads.csv.gz"}
    all_joined=[]
    for aim,file in variants.items():
        n=pd.read_csv(file,low_memory=False)
        n=n[n.domain.eq("numerical_controlled_cylinder")&n.checkpoint.eq(n.checkpoint.max())]
        m=n.set_index([*KEY,"arm"]).mse.unstack("arm")[["native_recurrent",STRONG,"simple_refit"]]
        selected=m.join(old[["native_material",STRONG,"simple_refit"]],how="inner",rsuffix="_previous")
        assert len(selected)==len(old)==len(m)
        for ref in (STRONG,"simple_refit"):
            assert np.allclose(selected[ref],selected[ref+"_previous"],rtol=1e-5,atol=2e-9)
        all_joined.append(selected.drop(columns=[STRONG+"_previous","simple_refit_previous"]).reset_index().assign(variant=aim))
    joined=pd.concat(all_joined,ignore_index=True)
    joined.to_csv(out/"previous_moving_matched.csv.gz",index=False)
    outcomes=[]
    for variant,g in joined.groupby("variant"):
        for scope,v in (("all",g),("shared_clock",g[(g.rate.eq(1)&g.lead.mod(2).eq(0))|(g.rate.eq(2)&g.lead.le(10))])):
            for rate,z in v.groupby("rate"):
                for part,subset in (("all_physical_leads",z),("first_in_scope",z[z.lead.eq(z.lead.min())])):
                    if part=="first_in_scope" and scope=="shared_clock":
                        continue
                    stats=subset.melt(id_vars=["role","domain","file","rate"],value_vars=["native_recurrent","native_material"],
                                      var_name="arm",value_name="mse")
                    comp=paired(stats,"mse","arm","native_recurrent","native_material")
                    outcomes.append(dict(variant=variant,scope=scope,part=part,rate=rate,**comp))
    pd.DataFrame(outcomes).to_csv(out/"previous_moving_paired.csv",index=False)
    rec=dict(code=digest(Path(__file__)),source=digest(old_path),matched_leads_each=len(old),
             variant_count=len(variants),old_seeds_each=int(sizes.min()),cached_reference_match=True)
    (out/"previous_moving_receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
    print("Matched",len(old),"real leads per model to the previous moving model's three seeds.")


if __name__=="__main__":
    main()
