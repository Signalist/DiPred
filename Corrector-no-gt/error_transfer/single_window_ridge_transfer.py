"""Replay frozen single-window readouts on registered physical foil files."""
import argparse
import json
from pathlib import Path

import numpy as np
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
from .single_window_residual import FRAMES, checkpoint, load_one, measures, predict_cached
from .single_window_ridge_state import MODES, TAG as RIDGE, PatchRidge
from .train_signed_field import R

TAG = "single_window_ridge_transfer"
LOCK = R / f"{TAG}_registration.json"
SEEDS = (42, 7)
PROBES = (*MODES, "ordered_eight")
PAIRS = (("ordered", "no_corrector"), ("ordered", "unordered"), ("ordered", "framewise"),
         ("ordered", "ordered_eight"), ("framewise", "no_corrector"), ("framewise", "simple"),
         ("framewise", "wide_simple"), ("wide_simple", "no_corrector"))


def specification():
    return dict(
        backbone=sha(CHECKPOINT), protocol=sha(PROTOCOL), code=sha(Path(__file__)), frames=FRAMES,
        panels={p.name: sha(p) for p in (PREVIOUS, PROSPECTIVE)},
        weights={arm: sha(ROOT/"weights"/f"{RIDGE}_{arm}.pt") for arm in PROBES},
        simple={str(seed): sha(checkpoint("simple", seed)) for seed in SEEDS},
        wide={str(seed): sha(checkpoint("wide_simple", seed, RIDGE)) for seed in SEEDS},
        prior_use="Both archive panels have previously been studied. This readout and its comparison "
                  "models did not use them for training or selection. Access exactly the first 40 measured "
                  "frames, observing only the first 20 when releasing the forecast.",
    )


def paired(data):
    output = []
    for cohort, rows in data.groupby("dataset"):
        file_table = rows.groupby(["condition","file","arm"])[["mse","lag4","within","mean_field"]].mean().unstack()
        conditions = file_table.groupby(level=0).mean()
        conditions.index = pd.MultiIndex.from_arrays((conditions.index, ["Re"]*len(conditions)),
                                                      names=["condition", "file"])
        for metric in ("mse", "lag4", "within", "mean_field"):
            values = -conditions[metric]
            for arm, control in PAIRS:
                results = estimate(values.assign(field_energy=-values[control]), arm, control, True)
                results["groups"] = results.pop("files")
                output.append(dict(dataset=cohort, metric=metric, arm=arm, control=control,
                                   files=len(file_table), **results))
    return pd.DataFrame(output)


@torch.inference_mode()
def score():
    recorded = json.loads(LOCK.read_text())
    assert recorded == specification()
    native = Native()
    probes = {}
    for arm in PROBES:
        model = torch.load(ROOT/"weights"/f"{RIDGE}_{arm}.pt", map_location="cuda")
        assert model["backbone"] == recorded["backbone"]
        probes[arm] = PatchRidge(model["center"], model["standard"], model["weight"], model["bias"], model["mode"])
    competitors = {seed: {"simple": load_one("simple", seed), "wide_simple": load_one("wide_simple", seed, tag=RIDGE)}
                   for seed in SEEDS}
    rowsets = (("external_archive", json.loads(PREVIOUS.read_text())["cases"]),
               ("separate_foil", json.loads(PROSPECTIVE.read_text())["rows"]))
    assert not ({r["file"] for r in rowsets[0][1]} & {r["file"] for r in rowsets[1][1]})
    diagnostics, input_digests, calls = [], {}, 0
    for cohort, cases in rowsets:
        for row in cases:
            assert row["start"] == 0
            fields = part(row, 0, 2*FRAMES)
            prefix, truth = fields[:, :, :FRAMES].contiguous(), fields[:, :, FRAMES:]
            input_digests[row["file"]] = dict(prefix=digest(prefix), future=digest(truth))
            with Trajectory(native) as trace:
                raw, _ = trace.issue(Reference(None), None, prefix, 0)
            assert trace.calls == 4
            calls += trace.calls
            shared = {"no_corrector": raw, **{arm: raw + probe.correction(native, prefix, raw)
                                              for arm, probe in probes.items()}}
            for seed, models in competitors.items():
                variants = {**shared, **{name: predict_cached(model, native, prefix, raw)
                                         for name, model in models.items()}}
                for arm, prediction in variants.items():
                    diagnostics.append(dict(dataset=cohort, file=row["file"], condition=row["re"], seed=seed, arm=arm,
                                            **{k:v.item() for k,v in measures(prediction, truth).items()}))
        print(cohort, len(cases), flush=True)
    raw = R / f"{TAG}_windows.csv.gz"
    table = pd.DataFrame(diagnostics)
    table.to_csv(raw, index=False)
    report = paired(table)
    report.to_csv(R / f"{TAG}_paired.csv", index=False)
    (R / f"{TAG}_verification.json").write_text(json.dumps(
        dict(registration=sha(LOCK), input_digests=input_digests, output=sha(raw), denoiser_calls=calls), indent=2)+"\n")
    print(report.query('metric=="mse"').round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("freeze","score"))
    args = parser.parse_args()
    if args.task == "freeze":
        with LOCK.open("x") as handle:
            json.dump(specification(), handle, indent=2)
            handle.write("\n")
        print("registration", sha(LOCK), flush=True)
    else:
        score()
