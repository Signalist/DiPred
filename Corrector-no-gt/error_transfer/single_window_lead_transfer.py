"""Evaluate frozen lead-dependent readouts on both registered 20-to-20 foil panels."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .foil_archive import part
from .local_pulse_credit import Trajectory
from .reflected_residual_training import Reference
from .score_native_feedback_loss import estimate
from .single_window_lead_state import ARMS, PAIRS, TAG as LEAD, load_lead, weight_file
from .single_window_residual import FRAMES, measures
from .single_window_ridge_forecast import load_probe
from .single_window_ridge_transfer import PREVIOUS, PROSPECTIVE, TAG as RIDGE, digest
from .train_signed_field import R

TAG = "single_window_lead_transfer"
LOCK = R / f"{TAG}_registration.json"
REFERENCE = R / f"{RIDGE}_verification.json"
REFERENCE_DATA = R / f"{RIDGE}_windows.csv.gz"
METRICS = ("mse", "lag4", "within", "mean_field",
           "frame_1_5", "frame_6_10", "frame_11_15", "frame_16_20")


def specification():
    lead = R / f"{LEAD}_verification.json"
    weights = {arm: sha(weight_file(arm)) for arm in ARMS}
    assert weights == json.loads(lead.read_text())["weights"]
    assert sha(REFERENCE_DATA) == json.loads(REFERENCE.read_text())["output"]
    return dict(
        backbone=sha(CHECKPOINT), protocol=sha(PROTOCOL), code=sha(Path(__file__)), frames=FRAMES,
        panels={p.name: sha(p) for p in (PREVIOUS, PROSPECTIVE)},
        fit_receipt=sha(lead), weights=weights, comparison=sha(REFERENCE),
        prior_use="Both panels were previously studied with other readouts. None of their measured "
                  "fields informed the fitted lead weights or penalty selection.",
    )


def paired(table):
    output = []
    for cohort, panel in table.groupby("dataset"):
        files = panel.groupby(["condition", "file", "arm"])[list(METRICS)].mean().unstack()
        groups = files.groupby(level=0).mean()
        groups.index = pd.MultiIndex.from_arrays((groups.index, ["Re"]*len(groups)),
                                                 names=["condition", "file"])
        for metric in METRICS:
            for arm, control in PAIRS:
                values = groups[metric]
                stats = estimate((-values).assign(field_energy=values[control]), arm, control, True)
                stats["groups"] = stats.pop("files")
                output.append(dict(dataset=cohort, metric=metric, arm=arm, control=control,
                                   files=len(files), **stats))
    return pd.DataFrame(output)


@torch.inference_mode()
def score():
    assert json.loads(LOCK.read_text()) == specification()
    native = Native()
    readouts = {arm: load_lead(arm) for arm in ARMS}
    shared = load_probe("ordered")
    expected = json.loads(REFERENCE.read_text())["input_digests"]
    comparisons = pd.read_csv(REFERENCE_DATA)
    cohorts = (("external_archive", json.loads(PREVIOUS.read_text())["cases"]),
               ("separate_foil", json.loads(PROSPECTIVE.read_text())["rows"]))
    rows, calls = [], 0
    for cohort, cases in cohorts:
        for case in cases:
            assert case["start"] == 0
            file = case["file"]
            fields = part(case, 0, 2*FRAMES)
            prefix, truth = fields[:, :, :FRAMES].contiguous(), fields[:, :, FRAMES:]
            assert dict(prefix=digest(prefix), future=digest(truth)) == expected[file]
            with Trajectory(native) as trace:
                raw, _ = trace.issue(Reference(None), None, prefix, 0)
            assert trace.calls == 4
            calls += trace.calls
            predictions = {arm: raw + readout.correction(native, prefix, raw)
                           for arm, readout in readouts.items()}
            predictions["edited_lead"] = raw + readouts["lead_ordered"].correction(native, prefix, raw, scrambled=True)
            prior = comparisons[(comparisons.dataset == cohort) & (comparisons.file == file)]
            assert set(prior.seed) == {7, 42}
            for arm, prediction in (("no_corrector", raw), ("ordered", raw+shared.correction(native, prefix, raw))):
                values = measures(prediction, truth)
                previous = prior[prior.arm == arm]
                np.testing.assert_allclose(previous[list(METRICS)], [[values[k].item() for k in METRICS]]*2,
                                           rtol=1.e-6, atol=1.e-11)
            rows.extend(dict(dataset=cohort, file=file, condition=case["re"], seed=0, arm=arm,
                             **{k:v.item() for k,v in measures(prediction, truth).items()})
                        for arm, prediction in predictions.items())
        print(cohort, len(cases), flush=True)
    references = comparisons[comparisons.arm.isin(("no_corrector", "simple", "wide_simple", "ordered"))]
    references = references.assign(arm=references.arm.replace({"ordered": "shared_ordered"}))
    complete = pd.concat((pd.DataFrame(rows), references), ignore_index=True)
    path = R / f"{TAG}_windows.csv.gz"
    complete.to_csv(path, index=False)
    report = paired(complete)
    report.to_csv(R / f"{TAG}_paired.csv", index=False)
    (R / f"{TAG}_verification.json").write_text(json.dumps(
        dict(registration=sha(LOCK), comparison=sha(REFERENCE), output=sha(path),
             checked_input_digests=len(rows)//len(predictions), denoiser_calls=calls), indent=2) + "\n")
    print(report.query('metric in ["mse","lag4"]').round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("freeze", "score"))
    if parser.parse_args().task == "freeze":
        with LOCK.open("x") as file:
            json.dump(specification(), file, indent=2)
            file.write("\n")
        print("registration", sha(LOCK), flush=True)
    else:
        score()
