"""Score held acquisition files and the unchanged source holdout separately."""

import pandas as pd

from acquire_poitiers import sha_file
from analyze_alignment import render
from fit_facility import CONDITIONED,OUTPUT,ROOT
from fit_horizon_state import save_receipt
from physical_scores import fit_scores
from sampling_context.score_context import boot,gain
from score_components import checked
from score_decoder import fit_table

ARMS = ("mixed_facility","facility_only","source_continuation")


def run():
    path = ROOT/"score_facility"
    path.mkdir(exist_ok=True)
    reference = CONDITIONED/"facility"/"poitiers"
    current = checked(OUTPUT,"facility_leads.csv.gz")
    earlier = checked(reference,"physical_leads.csv.gz")
    names = ("native","simple_refit","joint_by_rate_lead","expert_frozen","fine_actual")
    refs = earlier[earlier.arm.isin(names)]
    data = pd.concat((current,refs),ignore_index=True)
    summary = []
    for stage in (240,480):
        sample = data[data.checkpoint.isin((0,stage))]
        for metric in ("mse","first","early5","late5","mean_field","dynamic","lag1","lag4"):
            p = sample.groupby(["group","file","arm"])[metric].mean().unstack()
            for a in ARMS:
                for b in ("frozen","issued",*names,*ARMS):
                    if a!=b and b in p:
                        summary.append(dict(arm=a,reference=b,checkpoint=stage,metric=metric,**boot(p[[a,b]],gain)))
    scores = pd.DataFrame(summary)
    scores.to_csv(path/"paired.csv",index=False)
    margins = data[data.checkpoint.isin((0,480))].groupby(["file","arm"])[
        ["mse","first","early5","late5","dynamic","lag1","lag4"]].mean()
    margins.to_csv(path/"files.csv")
    palette = dict(native="Native DiPred",simple_refit="SimpleRes",frozen="Frozen inverse MSE",
                   issued="No facility refit",mixed_facility="Balanced source and facility supervision",
                   facility_only="Only previous facility supervision",source_continuation="Only original source continuation",
                   joint_by_rate_lead="Strong learned combination")
    profiles = data[data.arm.isin(palette)&data.checkpoint.isin((0,480))].groupby(
        ["file","arm","lead"]).mse.mean().groupby(level=[1,2]).mean().unstack(0)
    assert profiles.index.tolist()==list(range(1,21))
    render(profiles,palette,path/"poitiers")
    profiles.to_csv(path/"curves.csv")
    raw = checked(OUTPUT,"source_hold.csv.gz")
    # Each source original is seen with five leave-file facility weights. Average these as repeated fits first.
    signature = ["scope","domain","file","group","boundary","origin","rate","arm","lead","checkpoint","seed"]
    active = [name for name in signature if name in raw]
    r = raw.groupby(active,as_index=False,dropna=False).mean(numeric_only=True)
    original = CONDITIONED/"expert_fits"/"42"
    known = checked(original,"physical_leads.csv.gz")
    known = known[known.fold.eq(0)&known.arm.isin(("frozen","expert_aligned"))]
    # Fold zero keeps only the matching original held trajectories.
    # Keep the original issued fallback at checkpoint 0 and compare it to both continuation budgets.
    known = known[(known.arm.eq("frozen"))|(known.checkpoint.eq(480))].assign(checkpoint=0)
    keys = ["scope","file","group","boundary","rate","lead"]
    expected = pd.MultiIndex.from_frame(r[keys].drop_duplicates())
    known = known[pd.MultiIndex.from_frame(known[keys]).isin(expected)]
    combined = pd.concat((r,known),ignore_index=True)
    tests = [(a,b) for a in ARMS for b in ("frozen","expert_aligned")]
    source = fit_scores(combined,tests,[240,480])
    assert not source.empty and set(source.scope)==set(r.scope) and set(source.arm)==set(ARMS)
    source.to_csv(path/"source_paired.csv",index=False)
    save_receipt(path,"receipt.json",code=sha_file(__file__),
                 sources={str(f.relative_to(ROOT.parent)):sha_file(f/"receipt.json")
                          for f in (OUTPUT,reference,original)},new_native_denoises=0,new_confirmation_opened=0)
    q = scores.query("checkpoint==480 and metric=='mse'")
    print(q[["arm","reference","effect_pct","file_lo","file_hi"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
