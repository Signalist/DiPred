"""Check coverage effects within the same geometry at predeclared causal activity levels."""

from pathlib import Path

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from fit_broad_coverage import ANCHOR_LABEL,OUT,ROOT
from fit_coverage_density import OUT as PRIOR
from fit_horizon_state import save_receipt
from medium_matching import matched_ids
from regime_data import HISTORY
from ridge_data import FOLDS
from score_components import checked
from train_prefix import configure

DESTINATION = ROOT/"measured_strata"
KEYS = ["scope","fold","file","group","boundary","rate"]
CONTRASTS = (
    ("wide_dose_paired_error",ANCHOR_LABEL),
    ("wide_dose_paired_error","wide_dose_direct"),
    ("wide_dose_paired_error","sparse_paired_error"),
    ("matched_dose_paired_error","legacy_paired_error"),
    ("native",ANCHOR_LABEL),
)


def descriptor(panel, subset):
    rows = panel.data["rows"].iloc[subset][["file","group","boundary","rate"]].copy()
    x = panel.data["x"][subset]
    b = panel.data["refs"]["native"][subset]
    h = panel.data["refs"][HISTORY][subset]
    activity = x.diff(dim=2).square().mean((1,2,3,4)).sqrt()
    stable = rows.rate.to_numpy()
    disagreement = (b-h).square().mean((1,2,3,4)).sqrt()
    return rows.assign(activity_m_s2=activity.cpu().numpy()/(.02*stable),
                       native_history_rms_m_s=disagreement.cpu().numpy())


def registered_strata():
    bank = MatchedWindows()
    receipts = []
    evaluations = []
    for fold,held_groups in enumerate(FOLDS):
        source,_,held,matched,*_ = bank.fold(fold)
        old = matched_ids(matched,len(source.data["rows"]))["measured"]
        levels = descriptor(source,old)
        # Equal weight for each training original determines both cutpoints.
        activity, disagreement = (levels.groupby("file")[k].median().median() for k in
                                  ("activity_m_s2","native_history_rms_m_s"))
        p = held[0]
        assert p.scope == "measured_original"
        values = descriptor(p,slice(None))
        assert set(values.group).issubset(held_groups)
        assert set(values.file).isdisjoint(levels.file)
        values["activity"] = np.where(values.activity_m_s2 >= activity,"high","low")
        values["disagreement"] = np.where(values.native_history_rms_m_s >= disagreement,"high","low")
        evaluations.append(values.assign(fold=fold,scope=p.scope))
        receipts.append(dict(fold=fold,training_originals=levels.file.nunique(),activity_split=activity,
                             disagreement_split=disagreement))
    return pd.concat(evaluations,ignore_index=True),pd.DataFrame(receipts)


def reduce_scores(frame, split):
    selected = frame[frame.scope.eq("measured_original")].merge(split,on=KEYS,validate="many_to_one")
    rng = np.random.default_rng(4704)
    output = []
    for label, block in (("full",selected),("later",selected[selected.lead.gt(1)])):
        table = block.groupby(["activity","disagreement","group","file","arm"]).mse.mean().unstack()
        for (activity,disagreement), group in table.groupby(level=["activity","disagreement"]):
            indices = group.index.get_level_values("group")
            n = indices.nunique()
            # Each replicate carries all originals in the selected Reynolds groups.
            by_group = group.groupby(level="group")
            sums,counts = by_group.sum(),by_group.size().to_numpy()
            draws = rng.integers(n,size=(4000,n))
            totals = counts[draws].sum(1)
            for a,b in CONTRASTS:
                before = group[b].mean()
                after = group[a].mean()
                al = sums[a].to_numpy()[draws].sum(1)/totals
                be = sums[b].to_numpy()[draws].sum(1)/totals
                effect = 100*(1-after/before)
                interval = np.quantile(100*(1-al/be),(.025,.975)) if n>=2 else (None,None)
                output.append(dict(region=label, activity=activity, disagreement=disagreement,arm=a,
                                   reference=b, files=len(group), groups=n, candidate_mse=after,
                                   reference_mse=before, effect_pct=effect, re_lo=interval[0],re_hi=interval[1]))
    return pd.DataFrame(output)


def run():
    strata,rules = registered_strata()
    old = checked(PRIOR/"42","physical_leads.csv.gz")
    new = checked(OUT/"42","physical_leads.csv.gz")
    current_tables = checked(ROOT/"scores_42","curves.csv")
    assert set(current_tables.lead) == set(range(1,21))
    from score_decoder import fit_table
    native,_,_,_ = fit_table()
    together = pd.concat((new,old[old.arm.str.startswith(("sparse_","dense_"))].assign(
        arm=lambda x:x.arm.str.replace(r"^dense_","legacy_",regex=True)),
                          native[native.arm.eq("native")]),ignore_index=True)
    scores = reduce_scores(together[together.checkpoint.isin([0,480])],strata)
    DESTINATION.mkdir(exist_ok=True)
    strata.to_csv(DESTINATION/"windows.csv",index=False)
    rules.to_csv(DESTINATION/"training_thresholds.csv",index=False)
    scores.to_csv(DESTINATION/"contrasts.csv",index=False)
    save_receipt(DESTINATION,"receipt.json",code=sha_file(Path(__file__)),
                 source=sha_file(OUT/"42/receipt.json"),scores=sha_file(ROOT/"scores_42/receipt.json"),
                 conditional_selection=False,new_native_denoises=0,new_confirmation_opened=0)
    print(scores.query("region=='full' and arm=='wide_dose_paired_error'").round(5).to_string(index=False),flush=True)


if __name__ == "__main__":
    configure()
    run()
