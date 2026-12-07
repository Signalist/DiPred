"""Isolate state quality and train/test state mismatch in an explicitly offline diagnostic."""

import pandas as pd
import torch

from acquire_poitiers import sha_file
import frame_reference
from fit_horizon_state import ROOT, add_rows, fixed_forecast, open_cache, pack, save_receipt
from fit_measured_scope import with_columns
from fit_signed_state import inputs
from initial_inputs import KEYS, fields, fold, sources
from matched_reference import OUT as JOINT, fixed_pairs
from physical_scores import fit_scores
from score_components import checked
from score_external import GZIP
from score_horizon import interval_raw

OUT = ROOT / "offline_state_bound"
ARMS = {
    "legal_at_fit_and_eval": ("legal", "legal"),
    "true_at_fit_and_eval": ("true", "true"),
    "true_at_fit_legal_at_eval": ("true", "legal"),
    "legal_at_fit_true_at_eval": ("legal", "true"),
    "same_energy_true_at_fit_and_eval": ("matched", "matched"),
    "same_energy_true_at_fit_legal_at_eval": ("matched", "legal"),
}


def states(signed, first):
    mag = signed.square().mean(dim=(1, 2, 3), keepdim=True).sqrt()
    wanted = first.square().mean(dim=(1, 2, 3), keepdim=True).sqrt()
    return dict(legal=first, true=signed, matched=signed * wanted / mag.clamp_min(1e-8))


@torch.inference_mode()
def run():
    panels, held, middle, provenance = sources()
    bank = fields((*panels.values(), middle))
    nested = open_cache()
    OUT.mkdir(exist_ok=True)
    rows = []
    for f, group in enumerate(held):
        _, _, train, panel, legal, ids, scope = fold(panels, group, middle, f)
        issued = nested["folds"][f]
        assert issued["scope"] == scope and issued["train_rows"] == train["rows"][KEYS].to_dict("records")
        assert issued["outer_rows"] == legal["rows"][KEYS].to_dict("records")
        d, v, z, u = (issued[k].cuda() for k in ("primary_train", "primary_outer", "seed_train", "seed_outer"))
        source, target = pack(train, bank, d, z), pack(legal, bank, v, u)
        train_s = states(train["y"][:, :, 0] - d[:, :, 0], z)
        held_s = states(legal["y"][:, :, 0] - v[:, :, 0], u)
        exact = fixed_forecast(v, u)[:, :, 0]
        train_e = train["y"] - d
        reference = inputs(panel, ids)
        for name, (before, after) in ARMS.items():
            a = fixed_pairs(source[0], train_s[before])
            b = fixed_pairs(target[0], held_s[after])
            coef = frame_reference.fit(a, train_e, source[-1].long())
            values = v + frame_reference.predict(b, coef, target[-1].long())
            values[:, :, 0] = exact
            add_rows(rows, reference, [(name, 480, values)], scope, 42, f)
        print(scope, f, "offline state diagnosis completed", flush=True)
    raw = with_columns(pd.DataFrame(rows))
    keys = ["scope", "file", "boundary", "rate", "lead"]
    base = checked(JOINT, "physical_leads.csv.gz").query("arm=='joint_by_rate_lead'")
    exact = base.merge(raw.query("arm=='legal_at_fit_and_eval'"), on=keys, validate="one_to_one")
    gap = (exact.mse_x - exact.mse_y).abs().max()
    assert gap < 1e-8 and len(exact) == len(base)
    pairs = [(a, "legal_at_fit_and_eval") for a in ARMS if a != "legal_at_fit_and_eval"]
    fit_scores(raw, pairs, (480,)).to_csv(OUT / "paired.csv", index=False)
    interval_raw(raw, pairs).to_csv(OUT / "interval_paired.csv", index=False)
    raw.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    save_receipt(OUT, "receipt.json", code=sha_file(__file__), archive=provenance, intentional_future_first_state_in_diagnostic=True,
                 future_frames_used_for_diagnostic_state=[1], first_forecast_unchanged=True,
                 exact_legal_parity=float(gap), new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    run()
