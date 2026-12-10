"""Validate fixed data, all physical leads, matched training draws and live issue receipts."""

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from estimability_data import CENTRES, HERE, MODES
from kinematics_data import digest
from score_directions import IDS


def csv(path):
    return pd.read_csv(path, low_memory=False)


def saved(path):
    return json.loads(path.read_text())


def check_grid(path, count, keys):
    rows = csv(path)
    assert len(rows) == count and not rows.duplicated(keys + ["lead"]).any()
    n = rows.groupby(keys).lead
    assert n.size().eq(20).all() and n.min().eq(1).all() and n.max().eq(20).all()
    assert rows.mse.notna().all() and rows.mse.ge(0).all()
    return rows


def main():
    probe = HERE / "screen"
    f = check_grid(probe / "physical_leads.csv.gz", 104640, IDS + ["scope", "centre", "arm"])
    per_lead = f.pivot(index=IDS + ["scope", "centre", "lead"], columns="arm", values="mse")
    assert (per_lead.bound_oracle <= per_lead.drop(columns="bound_oracle").min(axis=1) + 3e-7).all()
    raw = f.groupby(IDS + ["scope", "centre", "arm"])[["mse", "energy", "dot"]].mean()
    base = raw.xs("centre", level="arm").mse
    calc = raw.mse - raw.energy + 2 * raw["dot"]
    assert (calc - base).abs().max() < 3e-7
    note = saved(probe / "receipt.json")
    assert note["rows"] == len(f) and all(v["fit"] == 2087 for k, v in note["splits"].items() if k != "all")
    assert note["splits"]["all"]["query"] == 372
    assert note["code"] == digest(HERE / "probe.py") and note["weights"] == digest(probe / "weights.pt")
    params = torch.load(probe / "weights.pt", map_location="cpu")
    assert set(params) == {f"{c}/{a}" for c in CENTRES for a in MODES}
    assert all(set(fits) == set(note["splits"]) for fits in params.values())
    code_ref = "30612784"
    archived_code = subprocess.check_output(["git", "show", f"{code_ref}:./dense_hindcast.py"], cwd=HERE)
    for stage in ("dense", "dense_fixed_scale"):
        d = HERE / stage / "42"
        check_grid(d / "physical_leads.csv.gz", 59520, IDS + ["centre", "seed", "arm"])
        info = saved(d / "receipt.json")
        expected = hashlib.sha256(archived_code).hexdigest() if stage == "dense" else digest(HERE / "dense_hindcast.py")
        assert info["code"] == expected
        for variant, meta in info["models"].items():
            assert meta["weight"] == digest(d / f"{variant}.pt")
            assert meta["steps"] == 600 and meta["windows"] == 2199
            other = "dense" if stage == "dense_fixed_scale" else "dense_fixed_scale"
            pair = saved(HERE / other / "42" / f"{variant}.json")
            assert pair["sample_hash"] == meta["sample_hash"] and pair["trainable"] == meta["trainable"]
            history = csv(d / f"{variant}_training.csv")
            assert len(history) == 600 and history.correction_energy.iloc[0] == 0
            assert history.gradient.notna().all() and np.isfinite(history.loss).all()
    audit = csv(HERE / "issue_audit.csv")
    assert audit.denoises_per_window.eq(4).all() and len(audit) == 6
    assert audit.physical_mse_drift.max() < .015
    images = list(Path(HERE).rglob("*.png"))
    assert len(images) >= 36
    for image in images:
        with Image.open(image) as img:
            assert 2 * img.width == 5 * img.height
    print("Verified 40 fits, 6 dense weights, complete physical traces, matched draws and online issue bounds.")


if __name__ == "__main__":
    main()
