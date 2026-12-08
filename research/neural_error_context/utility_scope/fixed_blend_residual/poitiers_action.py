"""Test the issued ridge directions against the fixed half on the genuine masks."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from refinement_net import project
from stage_refinement_fields import HERE,MIXED,PREVIOUS,filestamp,trusted_bank

OUT=HERE/"poitiers_action"
sys.path.insert(0,str(MIXED))
from stress_poitiers import OLD,old_data


def run():
    from acquire_poitiers import write
    from sampling_context.score_context import boot,gain
    from score_external import GZIP,measurements

    torch.set_num_threads(4)
    source,issue=trusted_bank("poitiers_predictions")
    _,truth,targets=old_data(True)
    y=targets["y"]
    mask=targets["mask"]
    rows=[]
    for seed in issue["seeds"]:
        before=source["fields"][f"{seed}/fixed_half"]
        left=source["fields"][f"{seed}/motion_specialist"]
        right=source["fields"][f"{seed}/native_additive"]
        field=source["fields"][f"{seed}/matched_ridge"]
        delta=field-before
        direction=right-left
        along=project(delta,direction)
        outside=delta-along
        assert (outside*direction).mean((1,3,4)).abs().max()<2e-8
        for arm,point in (("fixed_half",before),("matched_ridge",field),("ridge_along",before+along),
                          ("ridge_outside",before+outside)):
            rows.extend(measurements(source["rows"],arm,seed,point,y,mask))
    physical=pd.DataFrame(rows)
    immediate=HERE/"poitiers"/"physical_leads.csv.gz"
    locked=json.loads((immediate.parent/"receipt.json").read_text())
    assert filestamp(immediate)==locked["products"][immediate.name]
    earlier=pd.read_csv(immediate).query('arm=="matched_ridge"')
    measured=physical.query('arm=="matched_ridge"')
    keys=["file","origin","lead","seed"]
    aligned=measured.merge(earlier,on=keys,validate="one_to_one",suffixes=("","_old"))
    assert len(aligned)==len(earlier)==len(measured)
    np.testing.assert_allclose(aligned.mse,aligned.mse_old,rtol=3e-6,atol=2e-9)
    for k,valid in (("first",physical.lead.eq(1)),("early5",physical.lead.le(5)),("late5",physical.lead.ge(16))):
        physical.loc[valid,k]=physical.loc[valid,"mse"]
    out=[]
    for measure in ("mse","first","early5","late5","dynamic","lag1","lag4"):
        panel=physical.groupby(["group","file","arm","seed"])[measure].mean().groupby(level=[0,1,2]).mean().unstack()
        for arm in ("ridge_along","ridge_outside","matched_ridge"):
            out.append(dict(arm=arm,reference="fixed_half",metric=measure,**boot(panel[[arm,"fixed_half"]],gain)))
    effect=pd.DataFrame(out)
    OUT.mkdir(exist_ok=True)
    physical.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    effect.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(source=filestamp(HERE/"source"/"poitiers_predictions.json"),target=truth,
               stored_model_parity=True,operator="full_grid_projection_evaluated_in_archive_mask",
               diagnostic_only=True,new_native_denoises=0,new_confirmation_opened=0,
               products={p.name:filestamp(p) for p in OUT.iterdir() if p.name!="receipt.json"},
               code=filestamp(Path(__file__))))
    print(effect.query('metric in ["mse","dynamic"]').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
