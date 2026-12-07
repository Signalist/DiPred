"""Score spatial-remainder candidates against matched and published physical references."""

from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from complement_state import ARMS
from fit_band_state import STEPS
from fit_complement import ROLES
from fit_horizon_state import save_receipt
from fit_medium_transfer import ROOT as PREVIOUS
from physical_scores import fit_scores
from score_components import checked
from score_medium import METRICS, phases, within_stratum

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT/"archived_references"
CURRENT = ROOT/"frequency_complement/42"
SOURCES = (CURRENT,ARCHIVE,PREVIOUS/"score/42",PREVIOUS/"controls/42",ROOT/"fits/42")
EXISTING = ("native","simple_refit","strong_fixed","seed_only","joint_ref_mixed","joint_ref_measured",
            "mixed_immediate_query","mixed_parallel_seed","measured_recurrent_seed","mixed_recurrent_seed",
            "band_ordered")
CANDIDATES = tuple(f"{role}_{arm}" for role in ROLES for arm in ARMS)
PLOTS = {
    "native":"Native DiPred","simple_refit":"SimpleRes","strong_fixed":"Frozen strong direct",
    "joint_ref_mixed":"Joint source reference","measured_recurrent_seed":"Measured recurrent",
    "mixed_high_signed":"Mixed signed remainder","mixed_high_motion":"Mixed equal-energy motion",
    "mixed_high_history":"Mixed history remainder","mixed_full_history":"Mixed full-field history",
    "measured_high_signed":"Measured signed remainder",
}


def read_scores():
    before,archived,previous,controls,earlier = [checked(p,"physical_leads.csv.gz") for p in SOURCES]
    competitors = pd.concat((previous,controls,earlier),ignore_index=True).query("arm in @EXISTING")
    full = pd.concat((before,archived,competitors),ignore_index=True)
    key = ["scope","fold","file","boundary","rate","lead"]
    for scope, q in full.groupby("scope"):
        target = q.query("arm=='strong_fixed'")[key]
        for a,p in q.groupby("arm"):
            roster = p[key].drop_duplicates()
            assert len(roster.merge(target,on=key,validate="one_to_one"))==len(target)==len(roster),(scope,a)
    assert not full.duplicated(key+["arm","checkpoint","seed"]).any()
    return full, sorted(archived.arm.unique())


def pairs_for(archived):
    pairs = [(a,b) for a in CANDIDATES for b in EXISTING]
    for role in ROLES:
        signed, motion, history, full = [f"{role}_{arm}" for arm in ARMS]
        pairs.extend((signed,b) for b in (motion,history,full,*archived))
        pairs += [(history,full),(motion,history)]
    pairs.extend(("mixed_"+a,"measured_"+a) for a in ARMS)
    pairs.extend(("band_ordered",b) for b in archived)
    return pairs


def plot(data, output):
    out = []
    v = data[data.checkpoint.isin((0,960)) & data.arm.isin(PLOTS)]
    for (scope,rate), p in v.groupby(["scope","rate"]):
        leads = p.groupby(["file","arm","lead"]).mse.mean()
        curve = leads.groupby(level=["arm","lead"]).mean().unstack("arm")
        render(curve,PLOTS,output/f"{scope}_{rate}")
        out.append(curve.reset_index().assign(scope=scope,rate=rate))
    pd.concat(out,ignore_index=True).to_csv(output/"curves.csv",index=False)
    files = sorted(output.glob("*.png"))
    assert len(files)==4*v.scope.nunique() and all(Image.open(f).size==(1500,600) for f in files)


def band_scores():
    raw = checked(CURRENT,"band_scores.csv.gz")
    indices = ["scope","role","arm","checkpoint","band","component","rate"]
    measures = ["reference_mse","alignment","energy","candidate_mse"]
    by_file = raw.groupby(indices+["file"])[measures].mean()
    stat = by_file.groupby(level=indices)[measures].mean()
    stat = pd.concat((stat,by_file.groupby(level=[*indices[:-1],"file"]).mean().groupby(
        level=indices[:-1]).mean().assign(rate=0).set_index("rate",append=True))).reset_index()
    stat["benefit_pct"] = 100*(1-stat.candidate_mse/stat.reference_mse)
    return stat


def run():
    data, archived = read_scores()
    out = ROOT/"frequency_complement/score"
    out.mkdir(parents=True,exist_ok=True)
    pairs = pairs_for(archived)
    scores = fit_scores(data,pairs,STEPS)
    scores.to_csv(out/"paired.csv",index=False)
    originals = phases(data)
    originals.to_csv(out/"original_scores.csv",index=False)
    originals.groupby(["scope","rate","arm","checkpoint"],as_index=False)[list(METRICS)].mean().to_csv(
        out/"absolute_scores.csv",index=False)
    within_stratum(data,pairs).to_csv(out/"interval_paired.csv",index=False)
    band_scores().to_csv(out/"band_summary.csv",index=False)
    plot(data,out)
    save_receipt(out,"receipt.json",code=sha_file(__file__),
                 sources={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in SOURCES},
                 new_native_denoises=0,new_confirmation_opened=0)
    a=scores.query("checkpoint==960 and rate==0 and view=='full' and metric=='mse' and arm in "
                   "['measured_high_signed','mixed_high_signed']")
    print(a[["scope","arm","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]]
          .round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
