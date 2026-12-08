"""Score original-level physical forecast pairs and audit the isolated residual increment."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from fit_diagonal_correction import SHELF as PREVIOUS
from fit_dictionary import STEPS
from fit_dynamics import OUT as ANCHOR_DATA
from fit_horizon_state import save_receipt
from fit_pair_correction import OUT, ROOT
from pair_model import ARMS
from physical_scores import fit_scores
from score_actual_transfer import anchor_parity
from score_components import checked
from score_decoder import fit_table
from score_dictionary import BASELINES, NAMES, curves
from score_medium import METRICS, phases
from score_supervised import later_only
from score_window import assert_common

NAMES.update(paired_error="Matched two-sided error", forward_error="Forward error only",
             mispaired_odd="Direction-misaligned error", motion_odd="Matched observed motion",
             direct="Matched direct increment", issued_experts="Frozen expert mixture",
             span_anchor="Frozen learned combination", diagonal_signed="Earlier signed residual",
             native_neural="Strong direct neural")
REFERENCE = (*BASELINES, "empirical_replayed", "issued_experts", "span_anchor", "diagonal_signed")


def run(seeds):
    fits = [OUT / str(seed) for seed in seeds]
    raw = [checked(folder, "physical_leads.csv.gz") for folder in fits]
    frozen = ANCHOR_DATA / "42"
    prior = PREVIOUS / "42"
    earlier = checked(frozen, "physical_leads.csv.gz")
    signed_reference = checked(prior, "physical_leads.csv.gz").query(
        "arm=='diagonal_signed' and checkpoint==480").assign(checkpoint=0)
    legacy, _, _, parents = fit_table()
    for frame in raw:
        for name in ("issued_experts", "span_anchor"):
            anchor_parity(frame, earlier, name, name)
    fixed = pd.concat((legacy[legacy.arm.isin(REFERENCE)], signed_reference), ignore_index=True)
    merged = pd.concat((*raw, fixed), ignore_index=True)
    assert_common(merged)
    pairs = [(name, ref) for name in ARMS for ref in REFERENCE]
    pairs.extend((ARMS[0], k) for k in ARMS[1:])
    out = ROOT / ("scores_"+"_".join(map(str, seeds)))
    out.mkdir(exist_ok=True)
    score = pd.concat((fit_scores(merged, pairs, STEPS), later_only(merged, pairs)), ignore_index=True)
    score.to_csv(out / "paired.csv", index=False)
    by_file = phases(merged)
    by_file.to_csv(out / "file_scores.csv", index=False)
    by_file.groupby(["scope", "rate", "arm", "checkpoint"])[list(METRICS)].mean().to_csv(
        out / "absolute_scores.csv")
    signed = pd.concat([checked(p, "signed_leads.csv.gz") for p in fits], ignore_index=True)
    np.testing.assert_allclose(signed.reference_mse-signed.twice_alignment+signed.action_energy,
                               signed.corrected_mse, rtol=3e-6, atol=2e-9)
    levels = ["scope", "rate", "arm", "seed"]
    measures = ["reference_mse", "twice_alignment", "action_energy", "corrected_mse"]
    parts = {"full": signed, "first": signed[signed.lead.eq(1)], "late5": signed[signed.lead.ge(16)]}
    table = [p.groupby(levels+["file"])[measures].mean().groupby(level=levels).mean().assign(region=name)
             for name, p in parts.items()]
    pd.concat(table).to_csv(out / "signed_utility.csv")
    if len(seeds) > 1:
        for seed, frame in zip(seeds, raw):
            piece = pd.concat((frame, fixed), ignore_index=True)
            pd.concat((fit_scores(piece, pairs, STEPS), later_only(piece, pairs))).to_csv(
                out / f"seed_{seed}.csv", index=False)
    curves(merged, out, 480, {"native", "simple_refit", "issued_experts", "span_anchor", *ARMS})
    save_receipt(out, "receipt.json", code=sha_file(Path(__file__)),
                 sources={str(path.relative_to(ROOT.parent)): sha_file(path / "receipt.json")
                          for path in (*fits, prior, frozen, *parents)},
                 new_native_denoises=0, new_confirmation_opened=0)
    print(score.query("rate==0 and view=='full' and checkpoint==480 and metric=='mse' and arm=='paired_error'")[
        ["scope", "reference", "effect_pct", "group_lo", "group_hi"]].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", type=int, choices=(42, 7, 109), nargs="+", default=[42])
    run(cli.parse_args().seeds)
