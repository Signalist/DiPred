"""Reconcile already registered PIV metadata for a later matched source test."""

import json
from pathlib import Path

import pandas as pd

from audit_coverage import write
from fit_phase import save
from fit_split_state import HERE
from kinematics_data import digest

OLD=HERE.parent/"material_innovation"/"vorticity_balance"/"measured_source_transfer"
ISSUED=HERE.parent/"staged_blend_state"/"issued"
OUT=HERE/"measured_preflight"


def main():
    train=pd.read_csv(OLD/"source_issue.csv")
    foil=pd.read_csv(OLD/"legacy_foil_clocks.csv")
    foreign=pd.read_csv(OLD/"source_disjointness.csv")
    stamp=json.loads((OLD/"source_target.json").read_text())
    assert stamp["products"]["source_disjointness.csv"]==digest(OLD/"source_disjointness.csv")
    assert len(train)==120 and train.file.nunique()==30 and train.group.nunique()==10
    assert len(foil)==31 and foil.file.nunique()==31
    assert set(foreign.file)==set(train.file) and foreign.external_overlap.sum()==0
    known=pd.concat([pd.read_csv(ISSUED/s/"roster.csv.gz").assign(known_scope=s)
                     for s in ("source","development")],ignore_index=True)
    links=known[["domain","file","input_sha256","known_scope"]]
    named=train[["domain","file"]].drop_duplicates().merge(links,on=["domain","file"],how="inner")
    exact=train[["domain","group","file","observed_sha"]].merge(links,left_on="observed_sha",right_on="input_sha256")
    measured_foil=foil[["file","dt_s","frames"]].merge(links[links.domain.eq("real_foil")],on="file")
    registered=train.groupby(["group","file","rate","dt"]).size().rename("issued_windows").reset_index()
    OUT.mkdir(exist_ok=True)
    registered.to_csv(OUT/"already_issued.csv",index=False)
    named.to_csv(OUT/"controlled_original_name_matches.csv",index=False)
    exact.to_csv(OUT/"controlled_observation_hash_matches.csv",index=False)
    measured_foil.to_csv(OUT/"foil_original_name_matches.csv",index=False)
    write(OUT/"inventory.json",dict(controlled_issued_windows=len(train),controlled_originals=train.file.nunique(),
                                   controlled_reynolds_groups=train.group.nunique(),foil_clock_records=len(foil),
                                   controlled_window_hash_matches=len(exact),controlled_named_record_matches=len(named),
                                   foil_named_record_matches=len(measured_foil),verified_numeric_view_does_not_establish_physical_disjointness=True,
                                   opened_only_registered_metadata=True,new_confirmation_opened=0))
    save(OUT,code=digest(Path(__file__)),controlled=digest(OLD/"source_issue.csv"),old_disjointness=digest(OLD/"source_disjointness.csv"),
         clocks=digest(OLD/"legacy_foil_clocks.csv"),prior_source=digest(ISSUED/"source"/"roster.csv.gz"),
         prior_development=digest(ISSUED/"development"/"roster.csv.gz"),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    main()
