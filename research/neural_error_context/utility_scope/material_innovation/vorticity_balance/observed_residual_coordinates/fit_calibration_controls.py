"""Replicate source-held scalar calibration against a matched shuffled frame."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from crossfit_native_coefficients import divided, schedule
from data_band import MatchedWindows
from fit_episode import strategy
from fit_horizon_state import save_receipt
from fit_joint_risk import DUAL_RUN, HISTORY_FITS, NATIVE_FITS
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import load
from fit_readout_calibration import ROOT as PREVIOUS, apply, ratios, subset
from fit_residual_coordinates import ROOT as PARENT, coefficients, get_bundle, restore, train
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from residual_coordinates import issue
from ridge_data import FOLDS
from score_components import checked
from score_external import GZIP
from train_prefix import configure

ROOT = PARENT / "calibration_controls"
SEEDS = (42, 7, 109)


def run():
    bank, archive = MatchedWindows(), HiddenArchive()
    out = ROOT / "fit"
    out.mkdir(exist_ok=True, parents=True)
    audited = PREVIOUS / "42_480"
    proof = out / "definition.json"
    names = ("fit_calibration_controls.py", "CALIBRATION_CONTROLS.md",
             "fit_readout_calibration.py", "fit_residual_coordinates.py", "residual_coordinates.py")
    models = [PARENT / "fits" / f"{s}_960" for s in SEEDS]
    identity = dict(code={p: sha_file(PARENT/p) for p in names}, source=bank.provenance,
                    native=sha_file(RECORD/"receipt.json"), expert_reference=sha_file(DUAL_RUN/"receipt.json"),
                    previous=sha_file(audited/"receipt.json"), seeds=list(SEEDS),
                    heads={str(s): sha_file(p/"receipt.json") for s,p in zip(SEEDS,models)})
    if not proof.exists():
        write(proof, identity)
    from run_innovations import read_json

    assert read_json(proof) == identity
    registered = checked(audited, "source_coefficients.csv").query("source=='head_held' and action=='scaled'")
    rows, coeff, fits = [], [], {}
    for fold in range(len(FOLDS)):
        p, _, targets, matched, _, cutoff, *_ = bank.fold(fold)
        base, proxy = strategy("measured", fold, 42, cutoff)
        endpoints = [load(h / str(fold) / "pair_mse", 960) for h in (NATIVE_FITS, HISTORY_FITS)]
        inv, _ = coefficients(fold)
        ids = matched_ids(matched, len(p.data["rows"]))["measured"]
        src = get_bundle(p, ids, archive, base, proxy, endpoints, inv, fold)
        meta = p.data["rows"].iloc[ids].reset_index(drop=True)
        y = p.data["y"][ids]
        oof = torch.full_like(src.anchor, torch.nan)
        for k, groups in enumerate(divided(meta)):
            test = meta.group.isin(groups).to_numpy()
            held, normal = np.flatnonzero(test).tolist(), np.flatnonzero(~test).tolist()
            assert set(meta.iloc[held].file).isdisjoint(meta.iloc[normal].file)
            result = out / str(fold) / str(k)
            j = 747+fold*17+k
            order = schedule(meta.iloc[normal].reset_index(drop=True), j)[:480]
            train(result, subset(src, normal), y[normal], order, [], "shifted_coords", j, sha_file(proof), False)
            oof[held] = issue(restore(result, 480), subset(src, held), "shifted_coords")
            fits[f"{fold}/{k}"] = sha_file(result/"receipt.json")
        assert oof.isfinite().all()
        scales = {"shifted_coords": ratios(meta, oof, y-src.anchor, "scaled"),
                  "observed_coords": {
                      r: src.anchor.new_tensor(registered.loc[registered.fold.eq(fold) & registered.rate.eq(r), "value"].to_numpy())
                      for r in (1, 2)
                  }}
        names = {"shifted_coords": "calibrated_shifted", "observed_coords": "calibrated_observed"}
        for mode, values in scales.items():
            for r, charge in values.items():
                assert charge.numel() == 1
                coeff.append(dict(fold=fold, rate=r, arm=names[mode], alpha=float(charge)))
        observed = set(tensor_keys(p.data["x"][ids]))
        for case in targets:
            assert observed.isdisjoint(tensor_keys(case.data["x"]))
            d = get_bundle(case, slice(None), archive, base, proxy, endpoints, inv)
            for seed, path in zip(SEEDS, models):
                records(rows, case, fold, "source_inverse", 0, seed, d.anchor.cpu())
                for mode, scale in scales.items():
                    h = restore(path / str(fold) / mode, 480)
                    delta = issue(h, d, mode)
                    records(rows, case, fold, "uncalibrated_"+mode, 0, seed, (d.anchor + delta).cpu())
                    calibrated = apply(case.data["rows"], delta, scale, "scaled")
                    records(rows, case, fold, names[mode], 0, seed, (d.anchor + calibrated).cpu())
        print(f"Fold {fold}: matched calibration evaluated on three frozen heads.", flush=True)
    raw = with_columns(pd.DataFrame(rows))
    key = ["scope", "file", "boundary", "rate", "arm", "checkpoint", "seed"]
    assert not raw.duplicated(key+["lead"]).any() and raw.groupby(key).lead.nunique().eq(20).all()
    raw.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(coeff).to_csv(out / "source_coefficients.csv", index=False)
    save_receipt(out, "receipt.json", definition=sha_file(proof), fits=fits, updates=len(fits)*480,
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
