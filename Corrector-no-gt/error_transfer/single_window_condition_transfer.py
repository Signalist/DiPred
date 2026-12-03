"""Replay the registered 20-to-20 paths with frozen conditioned residual transport."""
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
from .single_window_condition_transport import ARMS, PAIRS, REFERENCE, TAG as FIT, load_condition, predictions
from .single_window_lead_transfer import METRICS
from .single_window_residual import FRAMES, checkpoint, measures
from .single_window_ridge_transfer import PREVIOUS, PROSPECTIVE, TAG as FIRST, digest
from .single_window_split_origins import LOCK as SHIFTED, TAG as ORIGINS
from .single_window_transport_tangent import TAG as FIXED
from .single_window_transport_transfer import TAG as TRANSFER, load_model, registered_cases
from .train_signed_field import R

TAG = "single_window_condition_transfer"
LOCK = R / f"{TAG}_registration.json"
BASELINE = R / f"{TRANSFER}_tangent_windows.csv.gz"
RECEIPT = R / f"{TRANSFER}_tangent_verification.json"


def specification():
    fitted = R / f"{FIT}_verification.json"
    weights = {a: sha(checkpoint(a, 0, FIT)) for a in ARMS}
    assert weights == json.loads(fitted.read_text())["weights"]
    assert sha(BASELINE) == json.loads(RECEIPT.read_text())["output"]
    return dict(code=sha(Path(__file__)), protocol=sha(PROTOCOL), backbone=sha(CHECKPOINT), frames=FRAMES,
                fitted=sha(fitted), weights=weights, references=sha(RECEIPT),
                panels={p.name: sha(p) for p in (PREVIOUS, PROSPECTIVE, SHIFTED)},
                scope="Originally registered and file-interior 20-to-20 forecasts from previously scored trajectories.")


def paired(table):
    rows = []
    for cohort, data in table.groupby("dataset"):
        files = data.groupby(["condition", "file", "arm"])[list(METRICS)].mean().unstack()
        groups = files.groupby(level=0).mean()
        groups.index = pd.MultiIndex.from_arrays((groups.index, ["Re"]*len(groups)), names=["condition", "file"])
        for metric in METRICS:
            values = groups[metric]
            for arm, control in PAIRS:
                result = estimate((-values).assign(field_energy=values[control]), arm, control, True)
                rows.append(dict(dataset=cohort, metric=metric, arm=arm, control=control, files=len(files),
                                 groups=result.pop("files"), **result))
    return pd.DataFrame(rows)


@torch.inference_mode()
def score():
    assert json.loads(LOCK.read_text()) == specification()
    native = Native()
    fitted = {arm: load_condition(arm) for arm in ARMS}
    fixed = load_model("frame_spatial", 0, FIXED)
    original = json.loads((R / f"{FIRST}_verification.json").read_text())["input_digests"]
    alternate = json.loads((R / f"{ORIGINS}_verification.json").read_text())["inputs"]
    known = {(file, 0): value for file, value in original.items()}
    known.update({(r["file"], r["origin"]): {k:r[k] for k in ("prefix", "future")} for r in alternate})
    old = pd.read_csv(BASELINE).query("arm in @REFERENCE")
    rows, calls = [], 0
    for case in registered_cases():
        origin, file = case["start"], case["file"]
        data = part(case, origin, 2*FRAMES)
        h, y = data[:, :, :FRAMES].contiguous(), data[:, :, FRAMES:]
        assert dict(prefix=digest(h), future=digest(y)) == known[(file, origin)]
        with Trajectory(native) as trace:
            raw, _ = trace.issue(Reference(None), None, h, 0)
        assert trace.calls == 4
        calls += trace.calls
        reference = old[(old.file == file) & (old.origin == origin) & (old.arm == "frame_spatial")]
        assert len(reference) == 1
        replay = measures(raw+fixed.correction(native,h,raw), y)
        np.testing.assert_allclose(reference[list(METRICS)], [[replay[k].item() for k in METRICS]],
                                   rtol=1.e-6, atol=1.e-11)
        for arm, output in predictions(fitted, native, h, raw).items():
            values = measures(output, y)
            rows.append(dict(dataset=case["dataset"], file=file, origin=origin, condition=case["re"],
                             seed=0, arm=arm, **{k:v.item() for k,v in values.items()}))
    new = pd.DataFrame(rows)
    result = pd.concat((new,old), ignore_index=True)
    output = R / f"{TAG}_windows.csv.gz"
    result.to_csv(output, index=False)
    report = paired(result)
    report.to_csv(R / f"{TAG}_paired.csv", index=False)
    (R / f"{TAG}_verification.json").write_text(json.dumps(
        dict(registration=sha(LOCK), output=sha(output), denoiser_calls=calls,
             forecasts=new[["file","origin"]].drop_duplicates().shape[0]), indent=2)+"\n")
    print(report.query('metric in ["mse","lag4"]').round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("freeze","score"))
    if parser.parse_args().task == "freeze":
        with LOCK.open("x") as handle:
            json.dump(specification(), handle, indent=2)
            handle.write("\n")
        print("registration", sha(LOCK), flush=True)
    else:
        score()
