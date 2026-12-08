"""Verify fitted budget, group boundaries, products and plot dimensions."""

import gzip
import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd

from audit_coverage import write
from fit_mixed_piv import ARCHITECTURES, HERE, OUT, STEPS
from fit_phase import trusted
from kinematics_data import digest
from numeric_resample import OUT as RESAMPLE
from piv_bridge import OUT as BRIDGE, SPLITS

SEEDS = (42, 7, 109)
FOLDS = (0, 1, 2, 3, "deployment")


def fold_labels(folder, measured):
    spec = json.loads((folder/"definition.json").read_text())
    csv_path = folder/"substitutions.csv.gz"
    assert spec["matched_schedule"] == digest(csv_path)
    picked = pd.read_csv(csv_path)
    tag = spec["fold"]
    excluded = [] if tag == "deployment" else SPLITS[tag]
    assert tuple(spec["held_groups"]) == tuple(excluded)
    assert picked.step.tolist() == list(range(1, 1441))
    for col, rate in (("measured_i", "rate_i"), ("measured_j", "rate_j")):
        source = measured.iloc[picked[col]]
        assert source.panel.eq("source_new").all() and not source.group.isin(excluded).any()
        assert np.array_equal(source.rate.to_numpy(), picked[rate].to_numpy())
    a, b = (measured.file.iloc[picked[k]].to_numpy() for k in ("measured_i", "measured_j"))
    assert (a != b).all()


def traces(folder):
    r = trusted(folder, "train.csv")
    t = pd.read_csv(folder/"train.csv")
    assert r["parameters"] == 19616 and r["steps"] == 1440
    assert t.step.tolist() == list(range(1, 1441)) and np.isfinite(t.to_numpy()).all()
    assert t.decoder_gradient.iloc[0] > 0
    assert (t.loc[0, ["initial_gradient", "query_gradient", "state_gradient"]] == 0).all()
    assert (t.loc[1, ["initial_gradient", "query_gradient", "state_gradient"]] > 0).all()
    return t


def physical(folder):
    trusted(folder,"physical_leads.csv.gz")
    with gzip.open(folder/"physical_leads.csv.gz","rt") as rows:
        t = pd.read_csv(rows, usecols=["input_sha256", "arm", "checkpoint", "lead", "mse"])
    k = ["input_sha256", "arm", "checkpoint"]
    assert not t[[*k,"lead"]].duplicated().any()
    assert t.groupby(k).lead.nunique().eq(20).all()
    assert np.isfinite(t.mse).all() and t.mse.ge(0).all()
    return len(t)


def checked_receipts():
    folders = sorted(HERE.rglob("receipt.json"))
    for p in folders:
        r = json.loads(p.read_text())
        assert r.get("new_native_denoises",0) == r.get("new_confirmation_opened",0) == 0
        for f, h in r["products"].items():
            assert digest(p.parent/f) == h,(p,f)
    return len(folders)


def run():
    paths, tally, entries = [], [], 0
    measured = pd.read_csv(BRIDGE/"roster.csv.gz")
    for seed in SEEDS:
        for fold in FOLDS:
            folder = OUT/str(seed)/str(fold)
            trusted(folder, "substitutions.csv.gz")
            fold_labels(folder, measured)
            doses = ("half","full") if seed == 42 else ("full",)
            for arm in ARCHITECTURES:
                for dose in doses:
                    t = traces(folder/dose/arm)
                    paths.append(folder/dose/arm)
                    tally.append([str(seed), str(fold), dose, arm, t.seconds.iloc[-1]])
            suites = ("development","simulation") if fold == "deployment" else (
                "source_released","measured_expanded" if fold == 3 else "measured_original")
            entries += sum(physical(folder/scope) for scope in suites)
    for fold in range(4):
        path = RESAMPLE/str(fold)
        for arm in ARCHITECTURES:
            t = traces(path/"resample"/arm)
            paths.append(path/"resample"/arm)
            tally.append(["42", str(fold), "resample", arm, t.seconds.iloc[-1]])
        entries += physical(path/"source_released")
        entries += physical(path/("measured_expanded" if fold == 3 else "measured_original"))
    for mode in ("reset","detach"):
        path=HERE/"state_mechanism"/mode
        t=traces(path)
        paths.append(path)
        tally.append(["42","3","full",mode,t.seconds.iloc[-1]])
    entries += physical(HERE/"state_mechanism")
    facility=HERE/"poitiers"
    proof=trusted(facility,"physical_leads.csv.gz")
    assert proof["native_and_mask_lead_parity"] and proof["originals"] == 5
    raster=[*(HERE/"figures").glob("*.png"), *facility.glob("*.png")]
    for p in raster:
        with p.open("rb") as f:
            header=f.read(24)
            assert header[:8] == bytes.fromhex("89504e470d0a1a0a")
            assert struct.unpack(">II",header[16:24])==(1500,600)
    c=pd.read_csv(HERE/"figures"/"physical_curves.csv")
    assert c.groupby(["scope","rate","arm"]).lead.nunique().eq(20).all()
    assert len(raster) == 10
    # Recheck published summaries retain all selection and pressure panels.
    for scope in ("source_released","measured_original","measured_expanded","development","simulation"):
        actual=pd.read_csv(HERE/"scores"/"repeat"/scope/"paired.csv",dtype={"seed":str})
        assert set(actual.seed)=={"42","7","109","mean_seed"}
        assert set(actual.checkpoint) == set(STEPS)
    for scope in ("source_released","measured_original","measured_expanded"):
        p=pd.read_csv(HERE/"scores"/"resample"/scope/"paired.csv")
        assert any(p.reference.str.startswith("resample_"))
    count=checked_receipts()
    pd.DataFrame(tally,columns=["seed","fold","dose","form","seconds"]).to_csv(HERE/"training_seconds.csv",index=False)
    write(HERE/"verification.json",dict(receipts_fully_hashed=count, fits=len(paths), per_fit_steps=1440,
          physical_lead_entries=entries, native_denoises_added=0, new_confirmation_opened=0,
          complete_curves=len(raster), held_groups_excluded=True, parameter_count=19616,
          training_updates=len(paths)*1440, initial_prediction_equals_frozen=True,
          second_step_state_and_context_gradients=True, code=digest(Path(__file__))))


if __name__ == "__main__":
    run()
