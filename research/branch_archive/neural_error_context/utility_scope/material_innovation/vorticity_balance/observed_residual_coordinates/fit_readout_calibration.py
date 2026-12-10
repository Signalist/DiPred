"""Fit vector gains to head-held source predictions, retaining honest held evaluation."""

from dataclasses import fields

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from crossfit_native_coefficients import divided, schedule
from data_band import MatchedWindows
from fit_episode import strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt
from fit_joint_risk import DUAL_RUN, HISTORY_FITS, NATIVE_FITS
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import load
from fit_residual_coordinates import DEPENDENCY, ROOT as PARENT, coefficients, get_bundle, restore, train
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from residual_coordinates import Bundle, issue, perpendicular
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT = PARENT / "calibration"
STEPS = 480


def subset(data, idx):
    return Bundle(*(getattr(data, p.name)[idx] for p in fields(Bundle)))


def decompose(action):
    mean = action.mean(2, keepdim=True).expand_as(action)
    varying = action - mean
    return mean, varying, perpendicular(mean), perpendicular(varying)


def ratios(meta, action, residual, tag):
    w = action.new_tensor(1 / meta.file.map(meta.file.value_counts()).to_numpy())
    result = {}
    components = decompose(action) if tag != "scaled" else (action,)
    for k in (1, 2):
        idx = meta.rate.to_numpy() == k
        norm = (1., 1., .5, .5) if tag == "rotation" else (1., 1.)
        valid = (0., 0., -.5, -.5) if tag == "rotation" else (0., 0.)
        fits = []
        for d, lo, hi in zip(components, valid, norm):
            a = (residual[idx]*d[idx]).mean((1, 2, 3, 4))
            b = d[idx].square().mean((1, 2, 3, 4))
            fits.append(((a*w[idx]).sum() / (b*w[idx]).sum().clamp_min(1e-12)).clamp(lo, hi))
        result[k] = torch.stack(fits)
    return result


def apply(meta, action, trained, tag):
    ds = (action,) if tag == "scaled" else decompose(action)
    values = torch.stack([trained[rate] for rate in meta.rate])
    return sum(v[:, None, None, None, None] * d for v, d in zip(values.unbind(1), ds))


def run():
    bank, archive = MatchedWindows(), HiddenArchive()
    out = ROOT / "42_480"
    out.mkdir(exist_ok=True, parents=True)
    orig = PARENT / "fits/42_960"
    config = out / "definition.json"
    docs = ("fit_readout_calibration.py", "READOUT_CALIBRATION.md", "fit_residual_coordinates.py", "residual_coordinates.py")
    identity = dict(code={k: sha_file(PARENT / k) for k in docs}, original=sha_file(orig / "receipt.json"),
                    dual=sha_file(DUAL_RUN / "receipt.json"), source=bank.provenance,
                    native=sha_file(RECORD / "receipt.json"), prior=sha_file(DEPENDENCY / "receipt.json"))
    if not config.exists():
        write(config, identity)
    assert read_json(config) == identity
    rows, energy, audit, fit = [], [], [], {}
    for f in range(len(FOLDS)):
        a, _, targets, paired, _, cutoff, *_ = bank.fold(f)
        base, proxy = strategy("measured", f, 42, cutoff)
        models = [load(fit / str(f) / "pair_mse", 960) for fit in (NATIVE_FITS, HISTORY_FITS)]
        inverse, _ = coefficients(f)
        idx = matched_ids(paired, len(a.data["rows"]))["measured"]
        x = get_bundle(a, idx, archive, base, proxy, models, inverse, f)
        y = a.data["y"][idx]
        meta = a.data["rows"].iloc[idx].reset_index(drop=True)
        predicted = torch.full_like(y, torch.nan)
        for k, groups in enumerate(divided(meta)):
            mask = meta.group.isin(groups).to_numpy()
            keep, reserve = np.flatnonzero(~mask).tolist(), np.flatnonzero(mask).tolist()
            assert set(meta.iloc[keep].file).isdisjoint(meta.iloc[reserve].file)
            folder = out / str(f) / str(k)
            source = subset(x, keep)
            seed = 747 + f*17+k
            order = schedule(meta.iloc[keep].reset_index(drop=True), seed)[:STEPS]
            train(folder, source, y[keep], order, [], "observed_coords", seed, sha_file(config), False)
            fit[f"{f}/{k}"] = sha_file(folder / "receipt.json")
            model = restore(folder, STEPS)
            predicted[reserve] = issue(model, subset(x, reserve), "observed_coords")
        assert predicted.isfinite().all()
        net = restore(orig / str(f) / "observed_coords", STEPS)
        in_fit = issue(net, x, "observed_coords")
        methods = {}
        for source, d in (("head_held", predicted), ("head_in_fit", in_fit)):
            for tag in ("scaled", "window_parts", "rotation"):
                coef = ratios(meta, d, y-x.anchor, tag)
                methods[(source, tag)] = coef
                audit.extend(dict(fold=f, rate=k, source=source, action=tag, component=i, value=float(v))
                             for k, weights in coef.items() for i,v in enumerate(weights.tolist()))
        seen = set(tensor_keys(a.data["x"][idx]))
        for p in targets:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            d = get_bundle(p, slice(None), archive, base, proxy, models, inverse)
            actual = issue(net, d, "observed_coords")
            group = p.data["rows"]
            records(rows, p, f, "source_inverse", 0, 42, d.anchor.cpu())
            records(rows, p, f, "unscaled_observed", 0, 42, (d.anchor + actual).cpu())
            for (key, kind), vector in methods.items():
                name = f"{key}_{kind}"
                change = apply(group, actual, vector, kind)
                issued = d.anchor + change
                records(rows, p, f, name, 0, 42, issued.cpu())
                signed_rows(energy, p, name, "source_inverse", f, 42, 0, issued.cpu(), change.cpu())
        print(f"Fold {f}: complete source calibration of free vector actions", flush=True)
    leads = with_columns(pd.DataFrame(rows))
    key = ["scope", "file", "boundary", "rate", "arm", "checkpoint", "seed"]
    assert not leads.duplicated(key+["lead"]).any() and leads.groupby(key).lead.nunique().eq(20).all()
    leads.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(energy).to_csv(out / "signed_utility.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(audit).to_csv(out / "source_coefficients.csv", index=False)
    save_receipt(out, "receipt.json", definition=sha_file(config), fits=fit, updates=len(fit)*STEPS,
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
