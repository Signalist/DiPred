"""Average seeds inside each file, then perform the original-file paired analysis."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_alignment import paired, render
from fit_revision import SCREEN
from kinematics_data import digest
from revision_data import HERE
from revision_model import ARMS
from score_revision import DISPLAY, GROUP


SEEDS = {42:SCREEN,7:HERE/"replication/seed7",109:HERE/"replication/seed109"}
METRICS = ("mse","first","early5","late5","mean_field","dynamic","lag1","lag4")


def main():
    dest = HERE/"replication"
    result, tables = [], []
    for name in ("canonical","staggered"):
        fits = []
        per_seed = []
        lead_data = []
        for seed, root in SEEDS.items():
            receipt = json.loads((root/name/"score.json").read_text())
            assert receipt["code"]==digest(HERE/"score_revision.py") and receipt["seeds"]==[seed]
            hashes = []
            for arm in ARMS:
                pt = root/str(seed)/f"{arm}.pt"
                res = json.loads(pt.with_suffix(".json").read_text())
                assert digest(pt)==receipt["model_weights"][arm] and res["updates"]==900
                hashes.append(res["draw_hash"])
            assert len(set(hashes))==1
            fits.append(pd.read_csv(root/name/"files.csv.gz"))
            per_seed.append(pd.read_csv(root/name/"paired.csv"))
            lead_data.append(pd.read_csv(root/name/"curves.csv"))
        files = pd.concat(fits, ignore_index=True)
        baseline = files[files.arm.eq("fixed")].pivot(index=GROUP[1:],columns="seed",values="mse")
        assert np.ptp(baseline.to_numpy(),axis=1).max()==0
        assert files.groupby(GROUP[1:]).seed.nunique().eq(3).all()
        equal = files.groupby(GROUP[1:])[list(METRICS)].mean().reset_index()
        focus = equal[equal.domain.isin(("source","numerical_cylinder"))]
        for (a,d),block in focus.groupby(["anchor","domain"]):
            refs = set(block.arm)-{"aligned_revision"}
            for ref in refs:
                for metric in METRICS:
                    value = paired(block[block.arm.isin(("aligned_revision",ref))],metric,"arm","aligned_revision",ref)
                    if value:
                        result.append(dict(panel=name,anchor=a,domain=d,reference=ref,metric=metric,**value))
        tables.append(pd.concat(per_seed,ignore_index=True).assign(panel=name))
        leads = pd.concat(lead_data,ignore_index=True)
        leads = leads.groupby(["anchor","domain","rate","arm","lead"]).mse.mean().reset_index()
        leads.to_csv(dest/f"{name}_mean_curves.csv",index=False)
        for (a,d,r),block in leads.groupby(["anchor","domain","rate"]):
            if d in ("source","numerical_cylinder"):
                shown = block[block.arm.isin(DISPLAY)].pivot(index="lead",columns="arm",values="mse")
                assert shown.notna().all().all() and len(shown)==20
                render(shown,DISPLAY,dest/f"{name}_{a}_{d}_r{r}")
    pd.DataFrame(result).to_csv(dest/"pair_after_seed_mean.csv",index=False)
    pd.concat(tables,ignore_index=True).to_csv(dest/"pair_each_seed.csv.gz",index=False)
    (dest/"receipt.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)),seeds=list(SEEDS),original_files_are_statistical_units=True,
        canonical_and_staggered_had_existing_file_overlap=True,
        prediction_receipts={f"{seed}/{part}":digest(root/part/"score.json")
                             for seed,root in SEEDS.items() for part in ("canonical","staggered")},
        independent_confirmation_opened=0,
    ),indent=2)+"\n")
    print("Verified three matched seeds and aggregated inside each original file.")


if __name__=="__main__":
    main()
