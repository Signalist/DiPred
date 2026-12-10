"""Verify the matched checkpoint replay and score longer-budget SimpleRes."""

import numpy as np
import pandas as pd

from compare_bands_simple import DESTINATION, FIELDMATCH
from fit_matched_simple import SIMPLE, WIDTHS
from fit_phase import save, trusted
from run_gradient_probe import HERE
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

BUDGET = HERE/"matched_simple_extended"


def run():
    all_steps = trusted(BUDGET,"physical_leads.csv.gz")
    initial = trusted(SIMPLE,"physical_leads.csv.gz")
    main = trusted(DESTINATION/"replication","physical_leads.csv.gz")
    base = pd.read_csv(SIMPLE/"physical_leads.csv.gz",low_memory=False)
    full = pd.read_csv(BUDGET/"physical_leads.csv.gz",low_memory=False)
    key = [*FIELDMATCH,"arm","checkpoint","seed"]
    verify = base.merge(full,on=key,validate="one_to_one")
    assert len(verify)==len(base) and len(verify)==len(full.query("checkpoint<=768"))
    np.testing.assert_allclose(verify.mse_x,verify.mse_y,atol=1e-10,rtol=2e-6)
    maximum = float((verify.mse_x-verify.mse_y).abs().max())
    candidates = pd.read_csv(DESTINATION/"replication"/"physical_leads.csv.gz",low_memory=False).query(
        'arm in ["fine","native","joint","reference"]')
    data = pd.concat([full,*[candidates.assign(checkpoint=s) for s in sorted(full.checkpoint.unique())]],
                     ignore_index=True)
    ranges = []
    absolute = []
    for scope,g in data.groupby("scope"):
        risks=files(g,["arm","checkpoint"],["mse"])
        absolute.append(risks.groupby(["arm","checkpoint"]).mean().reset_index().assign(scope=scope))
        table = risks.mse.unstack(["arm","checkpoint"])
        for arm in WIDTHS:
            for left,right in [(("fine",384),(arm,2000)),((arm,2000),(arm,768)),((arm,2000),("native",384))]:
                f = table[[left,right]].copy()
                f.columns = [0,1]
                ranges.append(dict(scope=scope,arm=left[0],step=left[1],reference=right[0],reference_step=right[1],**boot(f,gain)))
    a=pd.DataFrame(ranges)
    out=BUDGET/"budget_comparison"
    out.mkdir(exist_ok=True)
    a.to_csv(out/"paired.csv",index=False)
    pd.concat(absolute,ignore_index=True).to_csv(out/"absolute.csv",index=False)
    save(out, code=filestamp(__file__), extended=all_steps["products"]["physical_leads.csv.gz"],
         matched=initial["products"]["physical_leads.csv.gz"], candidate=main["products"]["physical_leads.csv.gz"],
         matched_replayed_leads=len(verify), maximum_mse_difference=maximum,
         new_native_denoises=0, new_confirmation_opened=0)
    print(a[["scope","arm","step","reference","reference_step","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    run()
