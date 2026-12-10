"""File-paired physical results and separately scored observed-window diagnostics."""
import argparse

import pandas as pd

from acquire_poitiers import sha_file
from fit_episode import FITS
from fit_horizon_state import save_receipt
from fit_response_reliability import ROOT, STEPS
from physical_scores import fit_scores
from probe_response_reliability import BANKS, COVARIATES
from response_reliability import ARMS
from score_components import checked
from score_direction_readout import NAMES, curves
from score_episode import REFS, old
from score_medium import METRICS, phases
from score_stage_directions import anchors
from score_window import assert_common

NAMES.update(response_anchor="Frozen strong forecast", response_signed="Signed validation",
             response_absolute="Absolute validation", response_rotated="Rotated validation",
             response_parallel="Matched parallel", response_history_query="History query",
             response_reset="Reset state", probe_signed_terminal_modes="Validation-aware terminal",
             probe_plain_terminal_modes="Terminal control", probe_oracle_terminal_modes="Terminal oracle",
             probe_signed_history_modes="Validation-aware history",
             probe_plain_history_modes="History control", probe_oracle_history_modes="History oracle")


def confirm_anchor(block, other, name):
    pd.testing.assert_series_equal(anchors(block, "response_anchor"), anchors(other, name),
                                   rtol=1e-7, atol=1e-12)


def probe_tables(path, out):
    q = checked(path, "observed_late_error.csv")
    dims = ["scope", "rate", "cut"]
    z = q.groupby(dims+["file"])[["blank", "response", "persistence"]].mean().groupby(level=dims).mean()
    z.assign(vs_blank=100*(1-z.response/z.blank),
             vs_persistence=100*(1-z.response/z.persistence)).to_csv(out / "observed_skill.csv")
    raw = checked(path, "fixed_direction_strata.csv.gz")
    dims = ["scope", "bank", "rate", "stratum"]
    fields = ["energy", "alignment", "oracle", "coefficient_mse"]
    totals = raw.groupby(dims+["file"])[["blocks", *fields]].sum()
    eligible = totals[totals.blocks > 0]
    ave = eligible[fields].div(eligible.blocks, axis=0).groupby(level=dims).mean()
    ave.assign(net=ave.alignment-ave.energy, signed_fraction=ave.alignment/ave.oracle,
               files=eligible.groupby(level=dims).size()).reset_index().to_csv(out / "strata.csv", index=False)


def main(which, role, seeds):
    refs, proofs = old()
    if which == "probe":
        path = ROOT / "probe"
        paths = [path]
        raw = checked(path, "physical_leads.csv.gz")
        out = ROOT / "score" / "probe"
        priority = [f"probe_signed_{b}" for b in BANKS]
        comparisons = [(a, f"probe_{k}_{b}") for a,b in zip(priority,BANKS) for k in COVARIATES
                       if k != "signed"]
        comparisons += [(k, "response_anchor") for k in
                        (*priority, *(f"probe_oracle_{b}" for b in BANKS))]
        labels = {a for a in raw.arm if a in NAMES}
        steps = [0]
    else:
        paths = [ROOT / "fits" / f"{role}_{seed}" for seed in seeds]
        raw = pd.concat([checked(path, "physical_leads.csv.gz") for path in paths], ignore_index=True)
        direct = [FITS / f"{role}_prefix_{seed}_480" for seed in seeds]
        same = pd.concat([checked(path, "physical_leads.csv.gz") for path in direct], ignore_index=True)
        confirm_anchor(raw, same, "episode_anchor")
        rings = [ROOT.parent / "local_native_correspondence" / "signed" / f"{role}_{seed}" for seed in seeds]
        signed = pd.concat([checked(p, "physical_leads.csv.gz").query("arm=='signed_patch'")
                            for p in rings], ignore_index=True)
        var = ["direct_moment", "ridge_signed", "ridge_mispaired"]
        raw = pd.concat((raw, same[same.arm.isin(var)], signed), ignore_index=True)
        paths += [*direct, *rings]
        priority = ["response_signed", "response_parallel"]
        controls = {*REFS, *ARMS, "response_anchor", "response_reset", "signed_patch", *var}
        comparisons = [(a,b) for a in priority for b in sorted(controls) if b!=a]
        labels = {*ARMS, "response_anchor", "direct_moment", "signed_patch", "measured_clock_reference"}
        steps = list(STEPS)
        out = ROOT / "score" / (f"{role}_" + "_".join(map(str, seeds)))
    data = pd.concat((raw, refs), ignore_index=True)
    assert_common(data)
    out.mkdir(parents=True, exist_ok=True)
    score = fit_scores(data, comparisons, steps)
    score.to_csv(out / "paired.csv", index=False)
    files = phases(data)
    files.to_csv(out / "file_scores.csv", index=False)
    dims = ["scope", "arm", "checkpoint", "rate"]
    files.groupby(dims)[list(METRICS)].mean().to_csv(out / "absolute.csv")
    curves(data, out, steps[-1], labels|{"native", "simple_refit"})
    if which == "probe":
        probe_tables(path, out)
    save_receipt(out, "receipt.json", code=sha_file(__file__),
                 inputs={str(p.relative_to(ROOT.parent)): sha_file(p / "receipt.json") for p in (*paths, *proofs)},
                 new_native_denoises=0, new_confirmation_opened=0)
    view = score.query("scope=='measured_original' and metric=='mse' and view=='full' and rate==0")
    print(view[view.checkpoint.eq(steps[-1])][["arm", "reference", "effect_pct", "group_lo", "group_hi"]]
          .round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("which", choices=("probe", "fit"))
    parser.add_argument("--role", choices=("measured", "mixed"), default="measured")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    a = parser.parse_args()
    main(a.which, a.role, a.seeds)
