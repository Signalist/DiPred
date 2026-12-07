"""Separate matched signed-innovation results from offline attention interventions."""
import argparse

import pandas as pd

from acquire_poitiers import sha_file
from fit_episode import FITS
from fit_horizon_state import save_receipt
from fit_relative_innovation import MODES
from fit_response_reliability import ROOT, STEPS
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES, curves
from score_episode import REFS, old
from score_medium import METRICS, phases
from score_response_reliability import confirm_anchor
from score_window import assert_common

NAMES.update(innovation_signed="Signed observed innovation", innovation_rotated="Rotated innovation",
             innovation_raw="Raw change", innovation_parallel="Parallel innovation",
             attention_signed="Original output", attention_uniform="Uniform support",
             attention_without_grade="Without confidence", offline_window_cut_oracle="Offline cutoff choice",
             attention_cut4="Cutoff 4 only", attention_cut6="Cutoff 6 only", attention_cut8="Cutoff 8 only")


def references():
    direct = FITS / "measured_prefix_42_480"
    current = ROOT / "fits" / "measured_42"
    earlier = ROOT.parent / "local_native_correspondence" / "signed" / "measured_42"
    before = checked(direct, "physical_leads.csv.gz")
    filed = checked(current, "physical_leads.csv.gz").query("arm in ('response_signed','response_parallel')")
    signed = checked(earlier, "physical_leads.csv.gz").query("arm=='signed_patch'")
    return before, [before[before.arm.isin(("direct_moment","ridge_signed"))], filed, signed], [direct,current,earlier]


def main(mode, role):
    out = ROOT / "score" / (f"attention_{role}" if mode == "attention" else "innovation_measured_42")
    out.mkdir(exist_ok=True, parents=True)
    refs, ids = old()
    if mode == "attention":
        src = ROOT / "attention" / role
        components = [checked(src,"physical_leads.csv.gz")]
        inputs = [src]
        names = set(components[0].arm)
        pairs = [(a,"attention_signed") for a in sorted(names-{"attention_signed"})]
        controls = names & set(NAMES)
        s = checked(src, "sensitivity.csv")
        dims = ["scope","arm","rate"]
        v = ["increment_energy","prediction_change_energy","state_change_energy","attention_mae","gate_mae"]
        g = s.groupby(dims+["file"])[v].mean().groupby(level=dims).mean()
        g.assign(relative_rms=(g.prediction_change_energy/g.increment_energy)**.5).to_csv(out/"sensitivity.csv")
        d = s[s.arm.eq("attention_signed")]
        counts = d.groupby(["scope","rate","selected_offline"]).size().rename("windows")
        counts.to_csv(out/"offline_selection_counts.csv")
        steps = [0]
    else:
        src = ROOT / "innovation" / "measured_42"
        raw = checked(src,"physical_leads.csv.gz")
        ref, extra, inputs = references()
        confirm_anchor(raw, ref, "episode_anchor")
        inputs.append(src)
        components = [raw,*extra]
        pairs = [("innovation_signed",k) for k in
                 (*sorted(set(MODES)-{"innovation_signed"}), "response_anchor", "response_signed",
                  "response_parallel", "signed_patch", "direct_moment", "ridge_signed", *REFS)]
        controls = {*MODES, "response_anchor", "response_signed", "signed_patch", "measured_clock_reference"}
        steps = list(STEPS)
        obs = checked(src, "observed_innovation.csv")
        grouping = ["scope","rate","cut"]
        z = obs.groupby(grouping+["file"])[["persistence","mapped"]].mean().groupby(level=grouping).mean()
        z.assign(persistence_gain_pct=100*(1-z.mapped/z.persistence)).to_csv(out/"observed_skill.csv")
    data = pd.concat([*components,refs],ignore_index=True)
    assert_common(data)
    q = fit_scores(data,pairs,steps)
    q.to_csv(out/"paired.csv",index=False)
    files = phases(data)
    files.to_csv(out/"file_scores.csv",index=False)
    files.groupby(["scope","arm","checkpoint","rate"])[list(METRICS)].mean().to_csv(out/"absolute.csv")
    curves(data,out,steps[-1],controls|{"native","simple_refit"})
    save_receipt(out,"receipt.json",code=sha_file(__file__),
                 inputs={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in (*inputs,*ids)},
                 new_native_denoises=0,new_confirmation_opened=0)
    print(q.query("scope=='measured_original' and metric=='mse' and view=='full' and rate==0")
          .query("checkpoint==@steps[-1]")[["arm","reference","effect_pct","group_lo","group_hi"]]
          .round(5).to_string(index=False),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("attention","innovation"))
    cli.add_argument("--role",choices=("measured","mixed"),default="measured")
    a = cli.parse_args()
    main(a.mode,a.role)
