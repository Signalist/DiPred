"""Compare common-error scale and directional alignment across disjoint originals and clocks."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from expert_risk import context, observation_terms, predict
from fit_episode import strategy
from fit_horizon_state import save_receipt
from fit_joint_risk import ROOT, NATIVE_FITS, HISTORY_FITS, by_rate, forecasts, geometry_source, restore
from fit_pair_state import load
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from paired_windows import paired_indices
from ridge_data import FOLDS
from score_external import GZIP
from train_prefix import configure

OUT = ROOT / "transfer_audit"
REGIONS = (("full", slice(None)), ("first5", slice(0, 5)), ("last5", slice(-5, None)))


def by_file(meta, pack, y, weight, scale, fold, scope):
    actual, cross = observation_terms(y, pack)
    d = weight - pack.weight
    pred_cross = d * pack.energy
    first = 2 * d * cross
    second = d.square() * pack.energy
    measures = {
        "current_mse": actual - first + second, "baseline_mse": actual,
        "alignment": first, "energy": second,
        "alignment_prediction_error": (pred_cross - cross).square(),
        "alignment_reference_error": cross.square(),
        "magnitude_prediction_error": (scale - actual).square(),
        "magnitude_reference_error": (pack.prior - actual).square()
    }
    parts = []
    for name, span in REGIONS:
        values = torch.stack([a[:, :, span].mean((1, 2, 3, 4)) for a in measures.values()], dim=1)
        extra = pd.DataFrame(values.cpu().numpy(), columns=list(measures))
        keys = meta[["file", "group", "rate", "boundary"]].reset_index(drop=True)
        parts.append(pd.concat((keys, extra), axis=1).assign(scope=scope, fold=fold, horizon=name))
    return pd.concat(parts, ignore_index=True)


def aligned_clocks(meta, data, y, weight, moment, scope, fold):
    fast, slow = paired_indices(meta)
    assert torch.equal(y[fast, :, 1::2], y[slow, :, :10])
    sq, q = observation_terms(y, data)
    fields = [sq, q, moment, (weight - data.weight) * data.energy, data.energy]
    measures = ("true_magnitude", "true_alignment", "estimated_magnitude",
                "estimated_alignment", "known_disagreement_energy")
    rows = []
    tags = meta.iloc[fast][["file", "group", "boundary"]].to_dict("records")
    for term, values in zip(measures, fields):
        a = values[fast, :, 1::2].flatten(3).squeeze(1).double()
        b = values[slow, :, :10].flatten(3).squeeze(1).double()
        c = (a * b).mean(2) / (a.square().mean(2) * b.square().mean(2)).clamp_min(1e-18).sqrt()
        means = [t - t.mean(2, keepdim=True) for t in (a, b)]
        dynamic = (means[0] * means[1]).mean(2) / (
            means[0].square().mean(2) * means[1].square().mean(2)
        ).clamp_min(1e-18).sqrt()
        for row, values in zip(tags, torch.stack((c, dynamic), dim=2).tolist()):
            rows.extend(dict(**row, term=term, fold=fold, scope=scope, common_lead=j,
                             physical_seconds=.04*j, cosine=v[0], centered_cosine=v[1])
                        for j, v in enumerate(values, 1))
    return rows


def run():
    prior = ROOT / "fits/42_960"
    bank, archive = MatchedWindows(), HiddenArchive()
    OUT.mkdir(exist_ok=True, parents=True)
    write(OUT / "definition.json", dict(code=sha_file(__file__), forecast_fit=sha_file(prior / "receipt.json"),
                                       source=bank.provenance, native=sha_file(RECORD / "receipt.json")))
    packages, consistency = [], []
    for fold in range(len(FOLDS)):
        p, _, panels, matching, _, cutoff, *_ = bank.fold(fold)
        base, proxy = strategy("measured", fold, 42, cutoff)
        models = [load(v / str(fold) / "pair_mse", 960) for v in (NATIVE_FITS, HISTORY_FITS)]
        source, yr, w, prior_scale, _, ids = geometry_source(fold, models, archive, base, proxy, p, matching)
        view = p.data["rows"].iloc[ids]
        fit = restore(prior / str(fold) / "joint_signed", 960)
        _, a, b = predict(fit, source, "joint_signed")
        packages.append(by_file(view, source, yr, a, b, fold, "source_head_in_fit"))
        consistency.extend(aligned_clocks(view, source, yr, a, b, "source_head_in_fit", fold))
        seen = set(tensor_keys(p.data["x"][ids]))
        for panel in panels:
            assert seen.isdisjoint(tensor_keys(panel.data["x"]))
            z, m, d = forecasts(panel, slice(None), archive, base, proxy, models)
            meta = panel.data["rows"]
            pack = context(z, m, d, by_rate(meta, w).clamp(0, 1), by_rate(meta, prior_scale))
            y = panel.data["y"]
            _, a, b = predict(fit, pack, "joint_signed")
            packages.append(by_file(meta, pack, y, a, b, fold, panel.scope))
            consistency.extend(aligned_clocks(meta, pack, y, a, b, panel.scope, fold))
        print(f"Fold {fold}: frozen source vs. held calibration and clock consistency.", flush=True)
    table = pd.concat(packages, ignore_index=True)
    table.to_csv(OUT / "risk_windows.csv.gz", index=False, compression=GZIP)
    cols = ["scope", "horizon", "rate"]
    values = ["current_mse", "baseline_mse", "alignment", "energy", "alignment_prediction_error",
              "alignment_reference_error", "magnitude_prediction_error", "magnitude_reference_error"]
    s = table.groupby(cols + ["file"])[values].mean().groupby(level=cols).mean()
    s.assign(mse_gain_pct=100*(1-s.current_mse/s.baseline_mse),
             directional_skill_pct=100*(1-s.alignment_prediction_error/s.alignment_reference_error),
             magnitude_skill_pct=100*(1-s.magnitude_prediction_error/s.magnitude_reference_error)).to_csv(
        OUT / "risk_summary.csv"
    )
    detail = pd.DataFrame(consistency)
    detail.to_csv(OUT / "paired_clocks.csv.gz", index=False, compression=GZIP)
    detail.groupby(["scope", "term", "common_lead", "file"])[["cosine", "centered_cosine"]].mean().groupby(
        level=[0, 1, 2]).mean().to_csv(OUT / "paired_clock_summary.csv")
    assert np.isfinite(detail[["cosine", "centered_cosine"]].to_numpy()).all()
    save_receipt(OUT, "receipt.json", definition=sha_file(OUT / "definition.json"), updates=0,
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
