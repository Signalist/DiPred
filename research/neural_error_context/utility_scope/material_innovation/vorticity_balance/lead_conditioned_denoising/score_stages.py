"""Verify stage checkpoints against registered windows and score matched references."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from fit_dynamics import OUT as DYNAMIC
from fit_horizon_state import save_receipt, verify
from fit_stages import ARMS, OUT, ROOT
from physical_scores import fit_scores
from run_innovations import read_json
from score_actual_transfer import anchor_parity
from score_components import checked
from score_decoder import fit_table
from score_dynamics import NAMES, curves
from score_medium import METRICS, phases
from score_supervised import later_only
from score_window import assert_common

NAMES.update(aligned_stage="Aligned internal stage changes", mispaired_stage="Mispaired internal stage changes",
             physical_stage="Physical stage changes", energy_stage="Stage-change energy")


def run():
    receipt = verify(OUT)
    folds = 3
    assert len(receipt["fits"]) == folds*len(ARMS)
    assert receipt["updates"] == folds*len(ARMS)*480
    assert receipt["new_native_denoises"] == receipt["new_confirmation_opened"] == 0
    setup = OUT / "definition.json"
    assert sha_file(setup) == receipt["definition"]
    spec = read_json(setup)
    assert all(sha_file(ROOT / f) == digest for f, digest in spec["code"].items())
    param_counts = set()
    for name, digest in receipt["fits"].items():
        path = OUT / name
        assert sha_file(path / "receipt.json") == digest
        fit = verify(path)
        assert fit["definition"] == receipt["definition"] and fit["examples"] == 3840
        param_counts.add(fit["parameters"])
        trace = pd.read_csv(path / "train.csv")
        assert trace.step.tolist() == list(range(1, 481))
        assert trace.update_energy.iloc[0] == 0
        assert (trace[["stage_gradient", "lead_gradient", "query_gradient"]].iloc[1] > 0).all()
    assert len(param_counts) == 1
    donors = checked(OUT, "donors.csv.gz")
    assert len(donors) == 1572 and donors.input_hash.ne(donors.donor_hash).all()
    assert donors.boundary.ne(donors.donor_boundary).all()
    frames = checked(OUT, "physical_leads.csv.gz")
    signed = checked(OUT, "signed_leads.csv.gz")
    np.testing.assert_allclose(signed.reference_mse-signed.twice_alignment+signed.action_energy,
                               signed.corrected_mse, rtol=3e-6, atol=2e-9)
    common = DYNAMIC / "42"
    earlier = checked(common, "physical_leads.csv.gz")
    for arm in ("span_anchor", "issued_experts"):
        anchor_parity(frames, earlier, arm, arm)
    legacy, _, _, parents = fit_table()
    anchors = ("native", "simple_refit", "native_neural", "history_neural", "source_lead_blend",
               "empirical_replayed", "published_fforma6")
    past = ("orthogonal_recurrent", "exact_recurrent")
    values = pd.concat((frames, earlier[earlier.arm.isin(past)], legacy[legacy.arm.isin(anchors)]),
                       ignore_index=True)
    assert_common(values)
    pairs = [(name, ref) for name in ARMS for ref in (*anchors, *past, "span_anchor", "issued_experts")]
    pairs += [(ARMS[0], ref) for ref in ARMS[1:]]
    out = ROOT / "scores"
    out.mkdir(exist_ok=True)
    score = pd.concat((fit_scores(values, pairs, (240, 480)), later_only(values, pairs)), ignore_index=True)
    score.to_csv(out / "paired.csv", index=False)
    stats = phases(values)
    stats.to_csv(out / "file_scores.csv", index=False)
    stats.groupby(["scope", "rate", "arm", "checkpoint"])[list(METRICS)].mean().to_csv(
        out / "absolute_scores.csv")
    curves(values, out, 480, {"native", "simple_refit", "issued_experts", "span_anchor", *ARMS})
    outputs = list(out.glob("*.png"))
    assert len(outputs) == 20 and all(Image.open(p).size == (1500, 600) for p in outputs)
    save_receipt(out, "receipt.json", code=sha_file(Path(__file__)), fit=sha_file(OUT / "receipt.json"),
                 trainable_parameters=param_counts.pop(),
                 sources={str(p.relative_to(ROOT.parent)): sha_file(p / "receipt.json") for p in (common, *parents)})
    query = score.query("rate==0 and view=='full' and checkpoint==480 and arm=='aligned_stage' and metric=='mse'")
    print(query[["scope", "reference", "effect_pct", "group_lo", "group_hi"]].round(5).to_string(index=False),
          flush=True)


if __name__ == "__main__":
    run()
