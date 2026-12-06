"""Reconcile the published linear and direct heads on the matched staggered panel."""

import json

import pandas as pd
import torch

from analyze_alignment import paired
from fit_material import set_device
from fit_phase import HERE, OUTPUT, STEPS
from kinematics_data import digest
from physical_metrics import rows
from revision_data import load_roles
from revision_refs import compare_simple


@torch.inference_mode()
def main():
    set_device()
    root = HERE / "mechanism"
    baselines = ("native", "simple_refit", "linear", "strong_direct", "ordinary_ridge")
    data, index, archive = load_roles(("source_selection",), ["x", "y", *baselines])
    compare_simple(data)
    assert len(index) == 45 and index.file.nunique() == 15
    bases = ["role", "domain", "file", "rate"]
    records = []
    for arm in baselines:
        records.extend(rows(index[[*bases, "origin", "shift"]].to_dict("records"), arm, data[arm], data["y"], data["simple_refit"]))
    raw = pd.DataFrame(records)
    assert len(raw) == 4500
    raw.to_csv(root / "released_staggered_physical_leads.csv.gz", index=False)
    means = raw.groupby([*bases, "arm"])["mse"].mean().reset_index()
    phase = pd.concat([pd.read_csv(OUTPUT / str(seed) / "physical_files.csv").assign(seed=seed) for seed in (42, 7, 109)])
    source = phase[phase.panel.eq("staggered") & phase.checkpoint.eq(STEPS[-1])]
    average = source.groupby([*bases, "arm"])["mse"].mean().reset_index()
    identity = [*bases, "arm", "origin", "shift", "lead"]
    screened = pd.read_csv(OUTPUT / "42" / "physical_leads.csv.gz", low_memory=False)
    screened = screened[screened.panel.eq("staggered") & screened.checkpoint.eq(STEPS[-1])]
    released = pd.read_csv(root / "released_staggered_physical_leads.csv.gz")
    overlap = released.merge(screened, on=identity, validate="one_to_one")
    assert overlap.groupby("arm").size().to_dict() == {"native": 900, "simple_refit": 900}
    native_match = overlap[overlap.arm.eq("native")]
    assert native_match.mse_x.equals(native_match.mse_y)
    gap = (overlap.mse_x - overlap.mse_y).abs() / overlap.mse_y.clip(lower=1e-12)
    assert gap.max() < 2e-4
    extra = means[~means.arm.isin(("native", "simple_refit"))]
    score = pd.concat((extra, average[average.arm.isin(("phase", "ordinary_logit", "strong_state_history", "native", "simple_refit"))]))
    result = []
    for ref in sorted(set(score.arm) - {"phase"}):
        subset = score[score.arm.isin(("phase", ref))]
        physical_mse = subset.groupby("arm")["mse"].mean()
        result.append(dict(reference=ref, phase_mse=physical_mse.loc["phase"], reference_mse=physical_mse.loc[ref],
                           **paired(subset, "mse", "arm", "phase", ref)))
    pd.DataFrame(result).to_csv(root / "released_staggered_paired.csv", index=False)
    stamp = dict(code=digest(HERE / "score_release_refs.py"), archive=archive, windows=len(index),
                 source_results={str(s): digest(OUTPUT / str(s) / "receipt.json") for s in (42, 7, 109)},
                 native_reference_mse_exact=True, refit_max_relative_difference=float(gap.max()),
                 simple_refit_from_original_screen=True, native_calls=0, confirmation_opened=0)
    (root / "released_staggered_receipt.json").write_text(json.dumps(stamp, indent=2) + "\n")


if __name__ == "__main__":
    main()
