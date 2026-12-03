"""Shift the same ordered readout's signed native changes in physical time."""
import json
from pathlib import Path

import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .data import ROOT
from .foil_archive import part
from .frozen_moving_patch_external import PREVIOUS, digest
from .local_pulse_credit import Trajectory
from .prospective_foil_release import DATA as PROSPECTIVE
from .reflected_residual_training import Reference
from .score_native_feedback_loss import estimate
from .signed_field_recurrence import UNIT
from .single_window_residual import FRAMES, measures
from .single_window_ridge_state import OUTPUT, TAG as RIDGE, features, reconstruction
from .single_window_ridge_transfer import TAG as TRANSFER
from .train_signed_field import R

TAG = "single_window_ridge_alignment"
CONTROL = ("advance", "delay")


def summarize(data, pairs):
    metrics = ("mse", "lag4", "mean_field", "within", "frame_6_10", "frame_11_15")
    rows = []
    for name, group in data.groupby("dataset"):
        filewise = group.groupby(["condition", "file", "arm"])[list(metrics)].mean().unstack()
        reg = filewise.groupby(level=0).mean()
        reg.index = pd.MultiIndex.from_arrays((reg.index, ["Re"]*len(reg)), names=["condition", "file"])
        for metric in metrics:
            values = -reg[metric]
            for arm, control in pairs:
                result = estimate(values.assign(field_energy=-values[control]), arm, control, True)
                groups = result.pop("files")
                rows.append(dict(dataset=name, metric=metric, arm=arm, control=control,
                                 files=len(filewise), groups=groups, **result))
    return pd.DataFrame(rows)


@torch.inference_mode()
def run():
    assert FRAMES == 20
    source = R / f"{TRANSFER}_windows.csv.gz"
    previous = json.loads((R / f"{TRANSFER}_verification.json").read_text())
    lock = R / f"{TRANSFER}_registration.json"
    registration = json.loads(lock.read_text())
    assert sha(source) == previous["output"] and sha(lock) == previous["registration"]
    path = ROOT / "weights" / f"{RIDGE}_ordered.pt"
    assert sha(path) == registration["weights"]["ordered"]
    saved = torch.load(path, map_location="cuda")
    assert saved["mode"] == "ordered"
    old = pd.read_csv(source)
    expected = old.query('arm=="ordered"').groupby(["dataset","file"]).mse.mean()
    native = Native()
    panels = (("external_archive", json.loads(PREVIOUS.read_text())["cases"]),
              ("separate_foil", json.loads(PROSPECTIVE.read_text())["rows"]))
    records, calls, largest_error = [], 0, 0.
    for cohort, cases in panels:
        for row in cases:
            fields = part(row, 0, 2*FRAMES)
            prefix, truth = fields[:, :, :FRAMES].contiguous(), fields[:, :, FRAMES:]
            assert previous["input_digests"][row["file"]] == dict(prefix=digest(prefix), future=digest(truth))
            with Trajectory(native) as trace:
                raw, _ = trace.issue(Reference(None), None, prefix, 0)
            calls += trace.calls
            x = features(native, prefix, raw, "ordered")
            changes = slice(4*OUTPUT, 5*OUTPUT)
            shifted = {"aligned": x}
            for arm, amount in (("advance", -5), ("delay", 5)):
                variant = x.clone()
                variant[..., changes] = x[..., changes].roll(amount, dims=1)
                shifted[arm] = variant
            for arm, feature in shifted.items():
                correction = ((feature-saved["center"])/saved["standard"]) @ saved["weight"] + saved["bias"]
                score = {k: v.item() for k, v in measures(raw + UNIT*reconstruction(correction), truth).items()}
                if arm == "aligned":
                    diff = abs(score["mse"] - expected.loc[(cohort, row["file"])])
                    assert diff < 2.e-8
                    largest_error = max(largest_error, diff)
                records.append(dict(dataset=cohort, file=row["file"], condition=row["re"], arm=arm, **score))
        print(cohort, len(cases), flush=True)
    diagnostics = pd.DataFrame(records)
    assert calls == 4*len(diagnostics)//len(shifted)
    output = R / f"{TAG}_windows.csv.gz"
    diagnostics.to_csv(output, index=False)
    comparisons = pd.concat([
        summarize(diagnostics, tuple(("aligned", arm) for arm in CONTROL)),
        summarize(old, (("ordered", "simple"), ("ordered", "wide_simple"))),
    ])
    comparisons.to_csv(R / f"{TAG}_paired.csv", index=False)
    (R / f"{TAG}_verification.json").write_text(json.dumps(
        dict(backbone=sha(CHECKPOINT), protocol=sha(PROTOCOL), code=sha(Path(__file__)),
             prior_registration=sha(lock), output=sha(output), prior_windows=sha(source),
             denoiser_calls=calls, frames=FRAMES, max_aligned_replay_error=largest_error), indent=2) + "\n")
    print(comparisons.query('metric in ["mse","lag4"]').round(5).to_string(index=False))


if __name__ == "__main__":
    run()
