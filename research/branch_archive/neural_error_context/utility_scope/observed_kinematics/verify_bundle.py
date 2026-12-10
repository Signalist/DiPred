"""Verify saved provenance, held splits, 20-lead physical scores and figure geometry."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from fit_probe import SCOPES, ARMS, retained
from kinematics_data import HERE, FIT, VALID, ANCHOR, cache_receipt, digest
from material_state import ARMS as MATERIAL

KEYS = ["role", "domain", "file", "member", "origin", "rate", "seed", "arm"]
OPTIONS = {"material_all": (1200, MATERIAL, "all"),
           "material_cylinder_high": (1200, ("material","eulerian","reverse_material"), "cylinder_high"),
           "material_budget_1800": (1800, ("material","eulerian","reverse_material","material_direct"), "all")}


def read(path):
    return json.loads(path.read_text())


def scores(file):
    frame = pd.read_csv(file)
    assert not frame.duplicated(KEYS+["lead"]).any(), file
    assert frame.lead.between(1,20).all(), file
    group = frame.groupby(KEYS)
    assert (group.lead.size() == 20).all(), file
    error = group.mse.mean()
    assert np.isfinite(error).all() and (error >= 0).all(), file
    np.testing.assert_allclose(error, group.dynamic.first() + group.mean_field.first(),
                               rtol=5e-6, atol=2e-10)
    return len(error)


def split(folder, scope):
    p = pd.read_csv(folder / "fit_scope.csv")
    for fold, block in p.groupby("fold"):
        frame = block.reset_index(drop=True)
        assert set(retained(frame.loc[frame.index.repeat(frame.windows)].reset_index(drop=True), scope)) == set(
            np.flatnonzero(frame.retained.repeat(frame.windows).to_numpy())), (folder, fold)
    return p[p.retained].groupby("fold").windows.sum().to_dict()


def audit():
    cached = {role: cache_receipt(role) for role in FIT + VALID}
    prior = digest(HERE.parent / "direction_adaptation" / "screen" / "physical_leads.csv.gz")
    windows = 0
    count = 0
    for scope in SCOPES:
        folder = HERE/scope
        sizing = split(folder, scope)
        r = read(folder/"score.json")
        assert r["new_native_calls"] == 0 and r["source_priors"] == prior
        hashes = set()
        for arm in ARMS:
            path = folder/f"{arm}_42_1200.pt"
            info = read(path.with_suffix(".json"))
            assert digest(path) == info["checkpoint"] == r["checkpoints"]["42"][arm]
            assert info["data"] == cached and info["code"] == digest(HERE/"fit_probe.py")
            assert info["fit"] == sizing["fit"] and info["validation"] == sizing["select"]
            hashes.add(info["matched_sampler"])
            t = pd.read_csv(folder/f"{path.stem}_training.csv")
            assert len(t) == 1201 and t.max_amplitude.iloc[0] == 0
            assert t.body_grad_norm.iloc[1:6].max() > 0
            count += 1
        assert len(hashes) == 1
        windows += scores(folder/"physical_leads.csv.gz")
    assert split(HERE/"matched_count", "matched_count") == split(HERE/"cylinder_high", "cylinder_high")
    assert split(HERE/"cylinder_high", "cylinder_high") == split(HERE/"cylinder_low", "cylinder_low")
    runhashes = {digest(HERE/"run_material.py"), hashlib.sha256(gzip.decompress(
        (HERE/"run_material_1200_snapshot.py.gz").read_bytes())).hexdigest()}
    for folder, (steps, arms, scope) in OPTIONS.items():
        root = HERE/folder
        scored = read(root/"scores.json")
        assert scored["calls_added"] == 0 and scored["reference"] == prior
        for arm in arms:
            p = root/f"{arm}_42_{steps}.pt"
            info = read(p.with_name(p.stem+"_identity.json"))
            assert info["fitted_scope"] == scope and info["frozen_center"] == digest(ANCHOR)
            assert info["material_code"] == digest(HERE/"material_state.py") and info["runner"] in runhashes
            assert info["checkpoint_sha"] == digest(p) == scored["weights"][p.name]
            t = pd.read_csv(p.with_name(p.stem+"_training.csv"))
            assert len(t) == steps + 1 and t.zero_step_rounding.iloc[0] <= 1e-7
            assert t.body_gradient.iloc[1:6].max() > 0
            count += 1
        windows += scores(root/"physical_leads.csv.gz")
    shapes = [*(HERE/"all"/"figures").glob("*.png"), *(HERE/"material_all"/"figures").glob("*.png")]
    for image in shapes:
        with Image.open(image) as im:
            assert im.width*2 == im.height*5, image
    assert len(shapes) == 44
    real_issue = pd.read_csv(HERE/"material_issue_audit.csv").set_index("arm")
    assert real_issue.native_denoises.to_dict() == {"material": 4, "material_history": 0}
    assert (real_issue.cached_single_mse_fraction_drift < .006).all()
    print(f"Verified {count} trained weight files, {windows} actual scored arm-windows, and 44 figures.")


if __name__ == "__main__":
    audit()
