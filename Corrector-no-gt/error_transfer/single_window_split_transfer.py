"""Replay split residual readouts on the two registered 20-to-20 foil panels."""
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
from .single_window_lead_state import load_lead
from .single_window_lead_transfer import METRICS, TAG as LEAD
from .single_window_residual import FRAMES, measures
from .single_window_ridge_transfer import PREVIOUS, PROSPECTIVE, TAG as SHARED, digest
from .single_window_split_state import ARMS, PAIRS, REFERENCES, TAG as SPLIT, load_split, path_for, predictions
from .train_signed_field import R

TAG = "single_window_split_transfer"
LOCK = R / f"{TAG}_registration.json"
REFERENCE = R / f"{LEAD}_verification.json"
REFERENCE_DATA = R / f"{LEAD}_windows.csv.gz"


def specification():
    fit = R / f"{SPLIT}_verification.json"
    weights = {arm: sha(path_for(arm)) for arm in ARMS}
    assert weights == json.loads(fit.read_text())["weights"]
    assert sha(REFERENCE_DATA) == json.loads(REFERENCE.read_text())["output"]
    return dict(
        backbone=sha(CHECKPOINT), protocol=sha(PROTOCOL), code=sha(Path(__file__)), frames=FRAMES,
        panels={p.name: sha(p) for p in (PREVIOUS, PROSPECTIVE)},
        fit=sha(fit), weights=weights, comparison=sha(REFERENCE),
        scope="Previously studied files with fixed source-only fit. Each case uses its first 20 "
              "physical velocity frames and is released before comparing to its next 20.",
    )


def paired(table):
    output = []
    for cohort, panel in table.groupby("dataset"):
        files = panel.groupby(["condition", "file", "arm"])[list(METRICS)].mean().unstack()
        means = files.groupby(level=0).mean()
        means.index = pd.MultiIndex.from_arrays((means.index, ["Re"]*len(means)), names=["condition", "file"])
        for metric in METRICS:
            values = means[metric]
            for arm, control in PAIRS:
                stat = estimate((-values).assign(field_energy=values[control]), arm, control, True)
                groups = stat.pop("files")
                output.append(dict(dataset=cohort, metric=metric, arm=arm, control=control,
                                   files=len(files), groups=groups, **stat))
    return pd.DataFrame(output)


@torch.inference_mode()
def score():
    assert json.loads(LOCK.read_text()) == specification()
    native = Native()
    nets = {arm: load_split(arm) for arm in ARMS}
    old = load_lead("lead_ordered")
    expected = json.loads((R / f"{SHARED}_verification.json").read_text())["input_digests"]
    prior = pd.read_csv(REFERENCE_DATA)
    cohorts = (("external_archive", json.loads(PREVIOUS.read_text())["cases"]),
               ("separate_foil", json.loads(PROSPECTIVE.read_text())["rows"]))
    rows, input_count, calls, mean_change = [], 0, 0, 0.
    for cohort, cases in cohorts:
        for case in cases:
            assert case["start"] == 0
            file = case["file"]
            data = part(case, 0, 2*FRAMES)
            history, truth = data[:, :, :FRAMES].contiguous(), data[:, :, FRAMES:]
            assert dict(prefix=digest(history), future=digest(truth)) == expected[file]
            input_count += 1
            with Trajectory(native) as trace:
                raw, _ = trace.issue(Reference(None), None, history, 0)
            assert trace.calls == 4
            calls += trace.calls
            replay = measures(raw+old.correction(native, history, raw), truth)
            previous = prior[(prior.dataset == cohort) & (prior.file == file) & (prior.arm == "lead_ordered")]
            np.testing.assert_allclose(previous[list(METRICS)], [[replay[k].item() for k in METRICS]],
                                       rtol=1.e-6, atol=1.e-11)
            forecasts = predictions(native, history, raw, nets)
            delta = (forecasts["split_ordered"]-forecasts["edited_split"]).mean(dim=2).abs().max().item()
            mean_change = max(mean_change, delta)
            rows.extend(dict(dataset=cohort, file=file, condition=case["re"], seed=0, arm=arm,
                             **{k:v.item() for k,v in measures(value, truth).items()})
                        for arm, value in forecasts.items())
        print(cohort, len(cases), flush=True)
    assert mean_change < 5.e-8
    result = pd.concat((pd.DataFrame(rows), prior[prior.arm.isin(REFERENCES)]), ignore_index=True)
    out = R / f"{TAG}_windows.csv.gz"
    result.to_csv(out, index=False)
    summary = paired(result)
    summary.to_csv(R / f"{TAG}_paired.csv", index=False)
    (R / f"{TAG}_verification.json").write_text(json.dumps(
        dict(registration=sha(LOCK), output=sha(out), verified_inputs=input_count,
             denoiser_calls=calls, max_edited_mean_change=mean_change), indent=2)+"\n")
    print(summary.query('metric in ["mse", "lag4"]').round(5).to_string(index=False))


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
