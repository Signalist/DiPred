"""Compare held physical forecasts and retain semantically isolated phase utility."""

from pathlib import Path

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt, verify
from fit_pair_correction import OUT as PREVIOUS
from fit_phase_error import ARMS, OUT, ROOT
from physical_scores import fit_scores
from run_innovations import read_json
from score_actual_transfer import anchor_parity
from score_components import checked
from score_decoder import fit_table
from score_dictionary import BASELINES, NAMES, curves
from score_medium import METRICS, phases
from score_supervised import later_only
from score_window import assert_common

NAMES.update(phase_paired="Two-sided phase correction", phase_forward="Forward-only phase correction",
             phase_rotated="Rotated phase direction", free_paired="Matched free orthogonal",
             paired_error="Two-sided free increment", issued_experts="Frozen expert mixture",
             span_anchor="Frozen learned combination")


def compare():
    ours = OUT/"42"
    past = PREVIOUS/"42"
    receipt = verify(ours)
    design = ours/"definition.json"
    assert sha_file(design) == receipt["definition"]
    assert all(sha_file(ROOT/f) == h for f, h in read_json(design)["code"].items())
    assert receipt["updates"] == 5760 and len(receipt["fits"]) == 12
    sizes = set()
    for key, digest in receipt["fits"].items():
        path = ours/key
        assert sha_file(path/"receipt.json") == digest
        model = verify(path)
        assert model["updates"] == 480 and model["examples"] == 3840
        sizes.add(model["parameters"])
        trace = pd.read_csv(path/"train.csv")
        assert np.isfinite(trace).all().all() and trace.step.tolist() == list(range(1, 481))
        assert trace.update_energy.iloc[0] == 0
        assert (trace[["free_head_grad", "phase_head_grad"]].iloc[0] > 0).all()
        assert (trace[["key_grad", "value_grad", "query_grad"]].iloc[1] > 0).all()
    assert len(sizes) == 1
    a = checked(ours, "physical_leads.csv.gz")
    b = checked(past, "physical_leads.csv.gz")
    previous = b[b.arm.isin(("span_anchor", "paired_error", "forward_error", "direct"))]
    anchor_parity(a, b, "issued_experts", "issued_experts")
    c, _, _, sources = fit_table()
    original = (*BASELINES, "empirical_replayed")
    values = pd.concat((a, previous, c[c.arm.isin(original)]), ignore_index=True)
    assert_common(values)
    refs = ("issued_experts", "span_anchor", "paired_error", "forward_error", "direct", *original)
    pairs = [(k, j) for k in ARMS for j in refs]+[(ARMS[0], k) for k in ARMS[1:]]
    out = ROOT/"score"
    out.mkdir(exist_ok=True)
    results = pd.concat((fit_scores(values, pairs, (240, 480)), later_only(values, pairs)), ignore_index=True)
    results.to_csv(out/"paired.csv", index=False)
    physical = phases(values)
    physical.to_csv(out/"file_scores.csv", index=False)
    physical.groupby(["scope", "rate", "arm", "checkpoint"])[list(METRICS)].mean().to_csv(out/"absolute_scores.csv")
    signed = checked(ours, "signed_leads.csv.gz")
    np.testing.assert_allclose(signed.reference_mse-signed.twice_alignment+signed.action_energy,
                               signed.corrected_mse, rtol=3e-6, atol=2e-9)
    signed[["arm", "component"]] = signed.arm.str.rsplit("_", n=1, expand=True)
    key = ["scope", "rate", "fold", "file", "boundary", "lead", "arm"]
    e = signed.pivot(index=key, columns="component", values="action_energy")
    # The phase and free velocity increments are spatially orthogonal at every lead.
    np.testing.assert_allclose(e.entire, e.phase+e.free, rtol=3e-5, atol=3e-10)
    labels = ["scope", "rate", "arm", "component"]
    parts = (("whole", signed), ("first", signed[signed.lead.eq(1)]), ("late5", signed[signed.lead.ge(16)]))
    m = ["reference_mse", "twice_alignment", "action_energy", "corrected_mse"]
    summary = pd.concat([z.groupby(labels+["file"])[m].mean().groupby(level=labels).mean().assign(region=region)
                         for region, z in parts])
    summary.assign(gain_pct=100*(summary.twice_alignment-summary.action_energy)/summary.reference_mse
                   ).to_csv(out/"phase_utility.csv")
    curves(values, out, 480, {"native", "simple_refit", "issued_experts", "span_anchor", *ARMS})
    save_receipt(out, "receipt.json", code=sha_file(Path(__file__)), parameters=sizes.pop(),
                 refs={str(p.relative_to(ROOT.parent)): sha_file(p/"receipt.json") for p in (ours, past, *sources)},
                 new_native_denoises=0, new_confirmation_opened=0)
    print(results.query("checkpoint==480 and view=='full' and rate==0 and metric=='mse' and arm=='phase_paired'")[
        ["scope", "reference", "effect_pct", "group_lo", "group_hi"]].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    compare()
