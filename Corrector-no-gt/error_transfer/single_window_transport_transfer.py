"""Compare frozen residual transport on registered 20-frame foil forecasts."""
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
from .signed_field_recurrence import UNIT
from .single_window_lead_transfer import METRICS
from .single_window_patch_transport import ARMS, EDITED, PAIRS, PRIMARY, REFERENCES, RESET, TAG as TRAIN
from .single_window_patch_transport import PatchTransport
from .single_window_residual import FRAMES, checkpoint, measures
from .single_window_ridge_transfer import PREVIOUS, PROSPECTIVE, TAG as SHARED, digest
from .single_window_split_origins import LOCK as SHIFTED, TAG as ORIGINS
from .single_window_split_state import load_split
from .single_window_split_transfer import TAG as INITIAL
from .single_window_transport_tangent import TAG as TANGENT
from .train_signed_field import R

TAG = "single_window_transport_transfer"
SOLVERS = {"adam": TRAIN, "tangent": TANGENT}


def specification(train_tag):
    fit = R / f"{train_tag}_verification.json"
    models = json.loads(fit.read_text())["models"]
    for seed, data in models.items():
        for arm in ARMS:
            assert sha(checkpoint(arm, int(seed), train_tag)) == data[arm]
    receipts = {name: R / f"{name}_verification.json" for name in (INITIAL, ORIGINS)}
    for name, path in receipts.items():
        assert sha(R / f"{name}_windows.csv.gz") == json.loads(path.read_text())["output"]
    return dict(backbone=sha(CHECKPOINT), protocol=sha(PROTOCOL), code=sha(Path(__file__)), fit=sha(fit),
                frames=FRAMES, models=models, training=train_tag, inputs={p.name: sha(p) for p in (PREVIOUS, PROSPECTIVE, SHIFTED)},
                comparisons={name:sha(path) for name,path in receipts.items()})


def paired(table):
    rows = []
    for cohort, panel in table.groupby("dataset"):
        files = panel.groupby(["condition", "file", "arm"])[list(METRICS)].mean().unstack()
        group = files.groupby(level=0).mean()
        group.index = pd.MultiIndex.from_arrays((group.index, ["Re"]*len(group)), names=["condition", "file"])
        for metric in METRICS:
            values = group[metric]
            for arm, control in PAIRS:
                result = estimate((-values).assign(field_energy=values[control]), arm, control, True)
                groups = result.pop("files")
                rows.append(dict(dataset=cohort, metric=metric, arm=arm, control=control,
                                 files=len(files), groups=groups, **result))
    return pd.DataFrame(rows)


def registered_cases():
    first = (("external_archive", json.loads(PREVIOUS.read_text())["cases"]),
             ("separate_foil", json.loads(PROSPECTIVE.read_text())["rows"]))
    for cohort, cases in first:
        for case in cases:
            assert case["start"] == 0
            yield dict(case, dataset=cohort)
    yield from json.loads(SHIFTED.read_text())["cases"]


def load_model(arm, seed, train_tag):
    data = torch.load(checkpoint(arm, seed, train_tag), map_location="cpu")
    assert (data["arm"], data["seed"], data["backbone"]) == (arm, seed, sha(CHECKPOINT))
    model = PatchTransport(arm)
    model.load_state_dict(data["model"])
    return model.cuda().eval().requires_grad_(False)


@torch.inference_mode()
def score(tag, lock, train_tag):
    receipt = json.loads(lock.read_text())
    assert receipt == specification(train_tag)
    native = Native()
    nets = {int(seed): {arm: load_model(arm, int(seed), train_tag) for arm in ARMS} for seed in receipt["models"]}
    old = load_split("split_ordered")
    beginning = json.loads((R / f"{SHARED}_verification.json").read_text())["input_digests"]
    shifted = json.loads((R / f"{ORIGINS}_verification.json").read_text())["inputs"]
    digests = {(file, 0): value for file, value in beginning.items()}
    digests.update({(row["file"], row["origin"]): {k: row[k] for k in ("prefix", "future")} for row in shifted})
    prior = pd.concat((pd.read_csv(R / f"{INITIAL}_windows.csv.gz").assign(origin=0),
                      pd.read_csv(R / f"{ORIGINS}_windows.csv.gz")), ignore_index=True)
    prior = prior[prior.arm.isin(REFERENCES)]
    rows, calls = [], 0
    for case in registered_cases():
        origin, file = case["start"], case["file"]
        data = part(case, origin, 2*FRAMES)
        h, y = data[:, :, :FRAMES].contiguous(), data[:, :, FRAMES:]
        assert dict(prefix=digest(h), future=digest(y)) == digests[(file, origin)]
        with Trajectory(native) as trace:
            raw, _ = trace.issue(Reference(None), None, h, 0)
        assert trace.calls == 4
        calls += trace.calls
        replay = measures(raw+old.correction(native, h, raw), y)
        prior_case = prior[(prior.file == file) & (prior.origin == origin) & (prior.arm == "split_ordered")]
        assert len(prior_case) == 1
        np.testing.assert_allclose(prior_case[list(METRICS)], [[replay[k].item() for k in METRICS]],
                                   rtol=1.e-6, atol=1.e-11)
        design = next(iter(nets.values()))[PRIMARY].design(native, h, raw)
        for seed, models in nets.items():
            spatial = models[PRIMARY]
            variants = {arm: model.normalized_correction(design) for arm, model in models.items()}
            variants.update({
                RESET: spatial.normalized_correction(design, RESET),
                EDITED: spatial.normalized_correction(design, "frame_spatial"),
            })
            for arm, value in variants.items():
                rows.append(dict(dataset=case["dataset"], file=file, condition=case["re"], origin=origin,
                                 arm=arm, seed=seed, **{k:v.item() for k,v in measures(raw+UNIT*value, y).items()}))
    new = pd.DataFrame(rows)
    out = R / f"{tag}_windows.csv.gz"
    full = pd.concat((prior, new), ignore_index=True)
    full.to_csv(out, index=False)
    summary = paired(full)
    summary.to_csv(R / f"{tag}_paired.csv", index=False)
    (R / f"{tag}_verification.json").write_text(json.dumps(
        dict(registration=sha(lock), output=sha(out), denoiser_calls=calls,
             windows=new[["file", "origin"]].drop_duplicates().shape[0]), indent=2)+"\n")
    print(summary.query('metric in ["mse","lag4"]').round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("freeze", "score"))
    parser.add_argument("--solver", choices=SOLVERS, default="adam")
    args = parser.parse_args()
    tag = f"{TAG}_{args.solver}"
    lock = R / f"{tag}_registration.json"
    training = SOLVERS[args.solver]
    if args.task == "freeze":
        with lock.open("x") as file:
            json.dump(specification(training), file, indent=2)
            file.write(chr(10))
        print("registration", sha(lock), flush=True)
    else:
        score(tag, lock, training)
