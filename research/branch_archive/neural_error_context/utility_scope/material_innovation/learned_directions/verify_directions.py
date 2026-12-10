"""Verify model identity, all lead records, equal-energy controls, and cold replays."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from fit_material import REFERENCES
from kinematics_data import digest
from learned_basis import ARMS, HERE, OUT
from train_directions import OBSERVATION_KEY


def verify(root,seed):
    path = root/str(seed)
    run = json.loads((path/"receipt.json").read_text())
    assert run["fit_windows"] == [2199,90] and run["evaluation_windows"] == [372,42]
    assert run["original_files_disjoint"] and run["confirmatory_files_opened"] == run["fit_native_calls"] == 0
    assert run["code"] == digest(HERE/"train_directions.py")
    assert run["model"] == digest(HERE/"learned_basis.py")
    choices = run["training"]
    for key in ("params","updates","draws_sha256","presentations"):
        assert len({arm[key] for arm in choices.values()}) == 1, key
    for arm, train in choices.items():
        assert train["step3_history_grad"] > 0 and train["step3_basis_grad"] > 0 and train["exact_initial"]
        assert train["truth_and_anchor_nan_invariant_inputs"]
        assert train["native_nan_invariant"] == (arm == "history_basis")
        for checkpoint, sha in train["weights"].items():
            assert digest(path/f"{arm}_{checkpoint}.pt") == sha
    leads = pd.read_csv(path/"physical_leads.csv.gz",low_memory=False)
    key = [*OBSERVATION_KEY,"checkpoint","arm"]
    assert set(leads.arm) == set(ARMS+REFERENCES)
    assert len(leads) == run["physical_records"] == 414*20*(len(ARMS)+len(REFERENCES))*len(run["checkpoints"])
    assert not leads.duplicated(key+["lead"]).any()
    coverage = leads.groupby(key,dropna=False).lead.agg(["size","min","max"])
    assert ((coverage["size"] == 20)&(coverage["min"] == 1)&(coverage["max"] == 20)).all()
    geometry = pd.read_csv(path/"window_geometry.csv.gz")
    assert len(geometry) == run["geometry_records"] == 414*len(run["checkpoints"])
    assert geometry.filter(like="__gram_error").abs().to_numpy().max() < 1e-3
    assert geometry.filter(like="__cap_overrun").to_numpy().max() < 2e-6
    shared = geometry.filter(like="__matched_energy").to_numpy()
    equal_energy_error = np.ptp(shared,axis=1)/np.maximum(shared.max(axis=1),1e-12)
    assert np.isfinite(shared).all() and equal_energy_error.max() < 5e-7
    scores = leads.groupby(key,dropna=False).mse.mean().unstack("arm")
    fact = geometry.set_index(key[:-1])
    assert np.allclose(scores["simple_refit"],fact.base.reindex(scores.index),atol=2e-9,rtol=1e-5)
    for arm in ARMS:
        actual = fact[f"{arm}__actual_mse"].reindex(scores.index)
        reconstructed = fact.base + fact[f"{arm}__actual_energy"]-2*fact[f"{arm}__actual_dot"]
        assert np.allclose(scores[arm],actual,atol=2e-9,rtol=1e-5)
        assert np.allclose(actual,reconstructed.reindex(scores.index),atol=2e-9,rtol=1e-5)
        if arm != "direct_field":
            assert (fact[f"{arm}__actual_mse"] >= fact[f"{arm}__refit_cap_mse"]-2e-9).all()
            assert (fact.base >= fact[f"{arm}__refit_matched_mse"]-2e-9).all()
    curves = pd.read_csv(path/"curves.csv")
    assert (curves.groupby(["panel","checkpoint","domain","stratum","arm"]).size()==20).all()
    figures = list(path.glob("*.png"))
    assert len(figures) >= 4
    for name in figures:
        with Image.open(name) as graph:
            assert 2*graph.width == 5*graph.height,name
    online = pd.read_csv(path/"online.csv")
    online_receipt = json.loads((path/"online.json").read_text())
    assert online_receipt["code"] == digest(HERE/"issue_directions.py")
    assert online.denoises.eq(4).all() and online.steps.eq("[99, 66, 33, 0]").all()
    assert len(online) == 2*len(ARMS) and online.windows.sum() == online_receipt["window_checks"] == 30
    assert np.isfinite(online.batch_one_ms).all()
    print("Verified",len(leads),"unique physical lead scores,",len(geometry),"geometry cases,",
          len(figures),"5:2 figures and",online_receipt["window_checks"],"real window-arm replays.")
    print("Max cap overrun",geometry.filter(like="__cap_overrun").to_numpy().max(),
          "relative equal energy difference",equal_energy_error.max(),
          "and online physical MSE relative drift",online.mse_ratio_drift.max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--seed",type=int,default=42)
    args = parser.parse_args()
    verify(args.out,args.seed)
