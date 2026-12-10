"""Identify additional calibration originals unused by either final head."""

import ast
import json
from pathlib import Path

import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=HERE/"refinement_support_metadata"
MIXED=HERE.parent/"mixed_piv_state"


def run():
    from acquire_poitiers import sha_file,write
    from fit_measured_scope import OUT as MEASURED
    from issue_measured_source import ENDPOINTS,EXPANDED,LOCK,ROOT,reserved_names
    from observed_balance import grid
    from register_prospective_band import COHORTS,canon,metarows

    known=json.loads(LOCK.read_text())
    catalog_path=COHORTS/"catalog.csv"
    assert sha_file(catalog_path)==known["binding"]["inventory"]
    outside,archived=reserved_names()
    eval_old=ROOT.parent/"independent_cylinder"/"modality_registration.json"
    eval_expanded=EXPANDED/"registration.json"
    old=json.loads(eval_old.read_text())["original_records"]
    rest=json.loads(eval_expanded.read_text())["source"]
    outside.update(canon(v["file"]) for v in old+rest)
    selected={canon(x["file"]) for x in known["cases"]}
    occupied=set()
    for seed in (42,7,109):
        file=MEASURED/str(seed)/"source_roster.csv"
        r=json.loads((file.parent/"receipt.json").read_text())
        assert r["products"][file.name]==sha_file(file)
        occupied.update(canon(name) for name in pd.read_csv(file).file.unique())
    known_train=pd.read_csv(MIXED/"measured_export"/"source_new.csv")
    assert set(known_train.file.map(canon))==selected and selected<=occupied
    catalog=pd.read_csv(catalog_path).query("domain=='real_controlled_cylinder'")
    allowed=catalog[catalog.official.eq("['remain']") &
                    catalog.previous_scored_or_training_roles.map(lambda s: bool(ast.literal_eval(s)))].copy()
    allowed=allowed[~allowed.file.map(canon).isin(outside)]
    metadata=metarows("controlled_cylinder","real")
    chosen,eligible={},{}
    for row in allowed.itertuples(index=False):
        item=metadata[canon(row.file)]
        if not item["regular"] or abs(item["dt"]-.02)>=2e-5 or item["dims"][1:] not in ([64,128],[128,256]):
            continue
        if item["available_frames"]<=ENDPOINTS[-1]+40:
            continue
        coordinates=grid(item)
        group=int(row.group)
        eligible[group]=eligible.get(group,0)+1
        if canon(row.file) not in occupied:
            assert canon(row.file) not in (selected|outside)
            chosen[row.file]=dict(file=row.file,group=group,record=item,coordinate_check=coordinates,
                                  prior_development_uses=ast.literal_eval(row.previous_scored_or_training_roles))
    assert eligible=={k["group"]:k["eligible"] for k in known["counts"]} and len(chosen)==15
    groups=((1781,9000),(3562,8062),(4406,6281),(2625,5343,7125,9843))
    OUT.mkdir(exist_ok=True)
    roster=OUT/"roster.json"
    write(roster,sorted(chosen.values(),key=lambda k:(k["group"],k["file"])))
    rows=[]
    for fold,excluded in enumerate(groups):
        fit=[k for k in chosen.values() if k["group"] not in excluded]
        rows.append(dict(fold=fold,held_groups=str(excluded),calibration_originals=len(fit),
                         calibration_groups=len({k["group"] for k in fit}),windows_per_original=4,
                         expected_prospective_training_windows=len(fit)*4))
    pd.DataFrame(rows).to_csv(OUT/"held_group_eligibility.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(Path(__file__)),prior_candidate_catalog=sha_file(LOCK),
          prior_calibration_roles_are_development=True,closed_reservations=archived,
          no_new_velocity_bytes_read=True,new_native_denoises=0,new_confirmation_opened=0,
          final_heads_unused_originals=len(chosen),rows_are_not_independent_confirmation=True,
          next_required_checks=["content deduplication after observation staging","subject-level training hash checks"],
          products={f.name:sha_file(f) for f in OUT.iterdir() if f.is_file() and f.name!="receipt.json"}))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
