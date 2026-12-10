"""Check a zero-increment learned residual over the strongest fixed source blend."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from crossfit_native_coefficients import divided, xpart
from data_band import MatchedWindows
from fit_episode import FITS, strategy
from fit_forecast_stress import direct, source_point
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import ROOT as PAIR, load
from fit_response_reliability import assemble
from fit_two_forecasts import ROOT as PRIOR, ARMS, data_profile, history_profile, restore, source_weight, train
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure
from two_forecast_operator import predict_two

ROOT = Path(__file__).resolve().parent / "blend_increment"
STEPS = (240, 480)
SEED = 42


def source_history(profile, meta, fold, old, receipts):
    values = torch.full_like(profile.anchor, torch.nan)
    for k, groups in enumerate(divided(meta)):
        ids = np.flatnonzero(meta.group.isin(groups).to_numpy()).tolist()
        name = f"{fold}/history_{k}"
        here = old / name
        assert sha_file(here / "receipt.json") == receipts[name]
        values[ids] = direct(load(here, 960), xpart(profile, ids))
    assert values.isfinite().all()
    return values


def reanchor(profile, alternate, direction, meta, weights):
    ratio = torch.stack([weights[rate] for rate in meta.rate]).clamp(0, 1)[:, None, :, None, None]
    anchor = profile.anchor + (ratio - .5) * direction
    return replace(profile, anchor=anchor), replace(alternate, anchor=anchor)


def run():
    old = PRIOR / "42_960"
    orders = FITS / "measured_prefix_42_480"
    fixed = PAIR / "fits" / "measured_42"
    history = PAIR / "strict_zero_native"
    root = ROOT / "42_480"
    root.mkdir(exist_ok=True, parents=True)
    definition = root / "definition.json"
    bank, archive = MatchedWindows(), HiddenArchive()
    identity = dict(code=sha_file(__file__), prior=sha_file(old / "receipt.json"),
                    native=sha_file(RECORD / "receipt.json"), data=bank.provenance,
                    arms=list(ARMS), budget=STEPS[-1], trained_with="true_future_physical_mse",
                    scope="Add a zero-initialized increment on the pre-fitted source lead blend")
    if not definition.exists():
        write(definition, identity)
    assert identity == read_json(definition)
    past_fits = read_json(old / "receipt.json")["fits"]
    registry = pd.read_csv(old / "source_lead_weights.csv")
    rows, receipts = [], {}
    for fold in range(len(FOLDS)):
        p, _, panels, matches, _, cutoff, *_ = bank.fold(fold)
        ix = matched_ids(matches, len(p.data["rows"]))["measured"]
        meta = p.data["rows"].iloc[ix]
        base, proxy = strategy("measured", fold, SEED, cutoff)
        a = load(fixed / str(fold) / "pair_mse", 960)
        h = load(history / str(fold) / "pair_mse", 960)
        z = assemble(p, ix, archive, base, proxy)
        native = source_point(z, meta, fold, a, "measured")
        historical = source_history(history_profile(p, ix, proxy), meta, fold, old, past_fits)
        source, motion, direction = data_profile(p, ix, z, native, historical)
        y = p.data["y"][ix]
        weights = source_weight(meta, source, y, direction)
        for rate, v in weights.items():
            expected = registry.query("fold==@fold and rate==@rate").sort_values("lead").weight.to_numpy()
            np.testing.assert_allclose(v.tolist(), expected, rtol=3e-5, atol=1e-6)
        source, motion = reanchor(source, motion, direction, meta, weights)
        seen = set(tensor_keys(p.data["x"][ix]))
        held = []
        for q in panels:
            assert seen.isdisjoint(tensor_keys(q.data["x"]))
            s = slice(None)
            z = assemble(q, s, archive, base, proxy)
            native = direct(a, z)
            historical = direct(h, history_profile(q, s, proxy))
            q0, q1, d = data_profile(q, s, z, native, historical)
            q0, q1 = reanchor(q0, q1, d, q.data["rows"], weights)
            held.append((q, q0, q1, d))
            records(rows, q, fold, "source_lead_blend", 0, SEED, q0.anchor.cpu())
        order = read_json(orders / str(fold) / "direct_moment" / "order.json")
        assert len(order) == STEPS[-1]
        for mode in ARMS:
            path = root / str(fold) / mode
            train(path, motion if mode == "motion_mix" else source, direction, y, order, held, SEED, mode,
                  sha_file(definition), False)
            receipts[f"{fold}/{mode}"] = sha_file(path / "receipt.json")
            for step in STEPS:
                net = restore(path, step)
                for q, q0, q1, d in held:
                    v = predict_two(net, q1 if mode == "motion_mix" else q0, d, mode)[0]
                    records(rows, q, fold, mode, step, SEED, v.cpu())
            print(f"Strongest-source-anchor increment fold {fold} {mode} finished", flush=True)
    raw = with_columns(pd.DataFrame(rows))
    dims = ["scope", "file", "rate", "boundary", "arm", "checkpoint", "seed"]
    assert not raw.duplicated(dims + ["lead"]).any() and raw.groupby(dims).lead.nunique().eq(20).all()
    raw.to_csv(root / "physical_leads.csv.gz", index=False, compression=GZIP)
    save_receipt(root, "receipt.json", definition=sha_file(definition), fits=receipts, updates=len(receipts) * STEPS[-1],
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
