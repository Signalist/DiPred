"""Score three-seed query attribution and seed-42 subspace retraining separately."""

import argparse
from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file
from diagonal_model import ARMS
from fit_diagonal_correction import ROOT, SHELF
from fit_dictionary import OUTPUT, STEPS
from fit_horizon_state import save_receipt
from fit_query_controls import MODES, OUT as QUERIES
from fit_subspaces import MODES as SPACES, OUT as SUBSPACES
from physical_scores import fit_scores
from replicate_core import OUT as REPLICATION
from score_components import checked
from score_diagonal import NAMES, curves
from score_decoder import fit_table
from score_dictionary import BASELINES
from score_medium import METRICS, phases
from score_supervised import later_only
from score_window import assert_common

NAMES.update(span_trained="Trained forecast span", orthogonal_trained="Trained orthogonal increment",
             linear_span="Source-fitted forecast span", observed_motion="Past motion instead of auxiliaries",
             history_query="Historical query")


def report(out, raw, reference, pairs, paths, labels, extra=()):
    out.mkdir(exist_ok=True)
    frame = pd.concat((*raw, reference), ignore_index=True)
    assert_common(frame)
    score = pd.concat((fit_scores(frame, pairs, STEPS), later_only(frame, pairs)), ignore_index=True)
    score.to_csv(out / "paired.csv", index=False)
    for seed, values in extra:
        fit_scores(pd.concat((values, reference), ignore_index=True), pairs, [480]).to_csv(
            out / f"seed_{seed}.csv", index=False)
    file = phases(frame)
    file.to_csv(out / "file_scores.csv", index=False)
    file.groupby(["scope", "rate", "arm", "checkpoint"])[list(METRICS)].mean().to_csv(out / "absolute_scores.csv")
    curves(frame, out, 480, labels)
    save_receipt(out, "receipt.json", code=sha_file(Path(__file__)),
                 sources={str(z.relative_to(ROOT.parent)): sha_file(z / "receipt.json") for z in paths},
                 new_native_denoises=0, new_confirmation_opened=0)
    show = score.query("view=='full' and rate==0 and metric=='mse' and checkpoint==480")
    print(show[show.reference.isin(("issued", *MODES, *SPACES, ARMS[3], "linear_span"))][
        ["scope", "arm", "reference", "effect_pct", "group_lo", "group_hi"]].round(5).to_string(index=False), flush=True)


def run(family):
    original, frozen = SHELF / "42", OUTPUT / "42"
    a = checked(original, "physical_leads.csv.gz")
    b = checked(QUERIES, "physical_leads.csv.gz")
    pair = (ARMS[0], ARMS[3])
    raw = pd.concat((a[a.arm.isin(pair)], b), ignore_index=True)
    archive, _, _, refs = fit_table()
    previous = checked(frozen, "physical_leads.csv.gz").query("arm in ['issued','frozen']")
    reference = pd.concat((previous, archive[archive.arm.isin(BASELINES)]), ignore_index=True)
    anchors = (original, frozen, QUERIES, *refs)
    if family == "replication":
        paths = [REPLICATION / str(seed) for seed in (7, 109)]
        frames = [raw, *(checked(path, "physical_leads.csv.gz") for path in paths)]
        pairs = [(x, y) for x in (*pair, *MODES) for y in ("issued", "frozen", *BASELINES)]
        pairs += [(ARMS[0], ARMS[3]), *((ARMS[3], x) for x in MODES)]
        report(ROOT / "score_replication", frames, reference, pairs, (*anchors, *paths),
               {"native", "issued", *pair, *MODES}, zip((42, 7, 109), frames))
    else:
        trial = checked(SUBSPACES, "physical_leads.csv.gz")
        names = (*SPACES, "linear_span")
        pairs = [(x, y) for x in names for y in ("issued", "frozen", ARMS[3], *BASELINES)]
        pairs += [(ARMS[3], x) for x in names]
        pairs += [(SPACES[0], "linear_span"), (SPACES[0], SPACES[1])]
        report(ROOT / "score_subspaces", (raw, trial), reference, pairs, (*anchors, SUBSPACES),
               {"native", "issued", ARMS[3], *names})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family", choices=("replication", "subspaces"))
    run(cli.parse_args().family)
