"""Score stronger measured coverage and equal-dose breadth without selecting by outcomes."""

from pathlib import Path

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from fit_broad_coverage import ANCHOR_LABEL, OUT, ROOT, TREATMENTS
from fit_coverage_density import OUT as PRIOR
from fit_horizon_state import save_receipt
from fit_pair_correction import OUT as PAIRED
from physical_scores import fit_scores
from score_actual_transfer import anchor_parity
from score_components import checked
from score_coverage_density import factorial as paired_interaction
from score_decoder import fit_table
from score_dictionary import BASELINES, NAMES, curves
from score_medium import METRICS, phases
from score_supervised import later_only
from score_window import assert_common

MODES = ("paired_error","direct")
REFERENCES = (*BASELINES,"empirical_replayed",ANCHOR_LABEL,"span_anchor")
DOSES = ("sparse", "legacy", *TREATMENTS)
CONTRASTS = (("matched_dose","legacy"),("wide_dose","matched_dose"),("wide_dose","sparse"),
             ("matched_dose","sparse"))


def arms(name):
    return tuple(f"{name}_{k}" for k in MODES)


def pairs():
    comparisons = [(k,r) for name in TREATMENTS for k in arms(name) for r in REFERENCES]
    for name in DOSES:
        comparisons.append((f"{name}_paired_error",f"{name}_direct"))
    for candidate,reference in (*CONTRASTS,("wide_dose","legacy")):
        comparisons.extend(zip(arms(candidate),arms(reference)))
    return comparisons


def interactions(score):
    subsets = []
    for candidate,reference in CONTRASTS:
        before = arms(reference)
        after = arms(candidate)
        frame = score[score.arm.isin((ANCHOR_LABEL,*before,*after))].copy()
        names = dict(zip((*before,*after),("sparse_paired_error","sparse_direct",
                                         "dense_paired_error","dense_direct")))
        frame["arm"] = frame.arm.replace(names)
        subsets.append(paired_interaction(frame).assign(candidate=candidate, reference=reference))
    return pd.concat(subsets,ignore_index=True)


def combine(new, prior, envelope, baselines):
    anchor_parity(new,prior,ANCHOR_LABEL,ANCHOR_LABEL)
    history = prior[prior.arm.str.startswith(("sparse_","dense_"))].copy()
    history["arm"] = history.arm.str.replace(r"^dense_","legacy_",regex=True)
    return pd.concat((new,history,envelope,baselines),ignore_index=True)


def run():
    new, previous, paired = OUT/"42",PRIOR/"42",PAIRED/"42"
    fore = checked(new,"physical_leads.csv.gz")
    prev = checked(previous,"physical_leads.csv.gz")
    fixed = checked(paired,"physical_leads.csv.gz")
    fixed = fixed[fixed.arm.eq("span_anchor")]
    stock,_,_,sources = fit_table()
    values = combine(fore,prev,fixed,stock[stock.arm.isin(REFERENCES)])
    assert_common(values)
    comps = pairs()
    stats = pd.concat((fit_scores(values,comps,(240,480)),later_only(values,comps)),ignore_index=True)
    dest = ROOT/"scores_42"
    dest.mkdir(exist_ok=True)
    stats.to_csv(dest/"paired.csv",index=False)
    interactions(values).to_csv(dest/"interaction.csv",index=False)
    detail = phases(values)
    detail.to_csv(dest/"file_scores.csv",index=False)
    detail.groupby(["scope","arm","rate","checkpoint"])[list(METRICS)].mean().to_csv(dest/"absolute_scores.csv")
    signed = checked(new,"signed_leads.csv.gz")
    np.testing.assert_allclose(signed.reference_mse-signed.twice_alignment+signed.action_energy,
                               signed.corrected_mse,rtol=3e-6,atol=2e-9)
    headers = ["scope","rate","seed","arm"]
    columns = ["reference_mse","twice_alignment","action_energy","corrected_mse"]
    groups = (("full",signed),("first",signed[signed.lead.eq(1)]),("late5",signed[signed.lead.ge(16)]))
    pd.concat([frame.groupby(headers+["file"])[columns].mean().groupby(level=headers).mean().assign(region=name)
               for name,frame in groups]).to_csv(dest/"signed_utility.csv")
    NAMES.update(matched_dose_paired_error="Broader originals, matched dose, paired error",
                 matched_dose_direct="Broader originals, matched dose, direct",
                 wide_dose_paired_error="Broader originals, high dose, paired error",
                 wide_dose_direct="Broader originals, high dose, direct",
                 legacy_paired_error="Original limited coverage, paired error",
                 legacy_direct="Original limited coverage, direct")
    shown = {"native","simple_refit",ANCHOR_LABEL,"span_anchor","sparse_paired_error",
             "legacy_paired_error","matched_dose_paired_error","wide_dose_paired_error","wide_dose_direct"}
    curves(values,dest,480,shown)
    save_receipt(dest,"receipt.json",code=sha_file(Path(__file__)),
                 references={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json")
                             for p in (new,previous,paired,*sources)},
                 new_native_denoises=0,new_confirmation_opened=0)
    view = stats.query("rate==0 and view=='full' and metric=='mse' and checkpoint==480")
    display = view[view.reference.isin((ANCHOR_LABEL,"matched_dose_direct","wide_dose_direct",
                                        "legacy_paired_error","matched_dose_paired_error","span_anchor"))]
    print(display[["scope","arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),
          flush=True)


if __name__ == "__main__":
    run()
