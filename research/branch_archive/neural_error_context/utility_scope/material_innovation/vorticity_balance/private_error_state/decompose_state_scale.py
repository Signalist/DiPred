"""Localize first-state directional headroom in orthogonal spatial bands."""

import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file
from fit_horizon_state import add_rows, fixed_forecast, open_cache, save_receipt
from fit_measured_scope import with_columns
from fit_signed_state import inputs
import frame_reference
from initial_inputs import KEYS, fields, fold, observed, sources
from matched_reference import OUT as JOINT
from physical_scores import fit_scores
from fit_private import ROOT
from score_components import checked
from score_external import GZIP
from score_horizon import interval_raw

OUT = ROOT / "spatial_diagnostic"
ARMS = ("joint_seed_legal_bands", "true_low_equal_energy", "true_high_equal_energy",
        "true_both_equal_energy")


def components(q):
    low = F.avg_pool2d(q, 4).repeat_interleave(4, dim=-2).repeat_interleave(4, dim=-1)
    high = q - low
    assert (high * low).mean(dim=(1,2,3)).abs().amax() < 1e-8
    return low, high


def match_norm(actual, legal):
    numerator = legal.square().mean(dim=(1,2,3), keepdim=True).sqrt()
    denominator = actual.square().mean(dim=(1,2,3), keepdim=True).sqrt()
    result = actual * (numerator / denominator.clamp_min(1e-8))
    check = (result.square().mean((1,2,3)).sqrt() - numerator.flatten()).abs().max()
    assert check < 1e-7
    return result


def split_arms(actual, legal):
    a, b = components(legal)
    x, y = (match_norm(t, s) for t, s in zip(components(actual), (a,b)))
    return dict(zip(ARMS, ((a,b),(x,b),(a,y),(x,y))))


def raw_basis(directions, initial_bands):
    extra = torch.stack(initial_bands, dim=1).unsqueeze(3).expand(-1, -1, -1, 20, -1, -1)
    return torch.cat((directions, extra), dim=1)


@torch.inference_mode()
def run():
    panels, groups, middle, provenance = sources()
    bank = fields((*panels.values(), middle))
    cache = open_cache()
    refs = checked(JOINT, "physical_leads.csv.gz").query("arm=='joint_by_rate_lead'")
    rows, coefficients = [], []
    for f, held in enumerate(groups):
        _, _, source, panel, legal, ids, scope = fold(panels, held, middle, f)
        release = cache["folds"][f]
        assert release["train_rows"] == source["rows"][KEYS].to_dict("records")
        assert release["outer_rows"] == legal["rows"][KEYS].to_dict("records") and release["scope"] == scope
        d, v, z, u = (release[k].cuda() for k in ("primary_train", "primary_outer", "seed_train", "seed_outer"))
        a, b = (frame_reference.fields(part, observed(part, bank), point) for part, point in ((source,d),(legal,v)))
        r, s = (frame_reference.rate_id(part, p) for part, p in ((source,d),(legal,v)))
        y, target = source["y"]-d, legal["y"]-v
        train_states, test_states = split_arms(y[:,:,0],z), split_arms(target[:,:,0],u)
        fixed = fixed_forecast(v,u)[:,:,0]
        batch = inputs(panel, ids)
        for risk in ARMS:
            first, second = raw_basis(a, train_states[risk]), raw_basis(b, test_states[risk])
            w = frame_reference.fit(first, y, r)
            prediction = v + frame_reference.predict(second, w, s)
            prediction[:,:,0] = fixed
            add_rows(rows, batch, [(risk, 480, prediction)], scope, 42, f)
            for i, table in enumerate(w.tolist(),1):
                coefficients.extend(dict(scope=scope, fold=f, arm=risk, rate=i, lead=j,
                                         legal_low=vector[-2], legal_high=vector[-1])
                                    for j, vector in enumerate(table,1))
        print(scope, f, "measured scale diagnosis complete", flush=True)
    raw = with_columns(pd.DataFrame(rows))
    assert raw.groupby(["scope","file","boundary","rate","arm","seed"]).lead.nunique().eq(20).all()
    full = pd.concat((raw, refs), ignore_index=True)
    pairs = [(arm, "joint_seed_legal_bands") for arm in ARMS[1:]] + [(ARMS[0], "joint_by_rate_lead")]
    fit_scores(full, pairs, (480,)).to_csv(OUT/"paired.csv", index=False)
    interval_raw(full, pairs).to_csv(OUT/"interval_paired.csv", index=False)
    raw.to_csv(OUT/"physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(coefficients).to_csv(OUT/"coefficients.csv", index=False)
    save_receipt(OUT, "receipt.json", code=sha_file(__file__), protocol=sha_file(OUT/"PROTOCOL.md"),
                 sources=provenance, reference=sha_file(JOINT/"receipt.json"),
                 true_future_frames_entering_diagnostic_state=[1], shapes=[4,4],
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    run()
