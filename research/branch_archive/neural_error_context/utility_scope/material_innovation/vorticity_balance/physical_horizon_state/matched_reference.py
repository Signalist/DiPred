"""Fit capacity-controlled source-only combinations on the same admitted state and clocks."""

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
import frame_reference
from fit_horizon_state import ROOT, add_rows, fixed_forecast, open_cache, pack, save_receipt
from fit_measured_scope import with_columns
from fit_signed_state import inputs
from initial_inputs import KEYS, fields, fold, sources
from score_external import GZIP

OUT = ROOT / "reference"
NAMES = ("joint_by_rate_lead", "joint_physical_spline", "joint_index_spline")
KNOTS = (0.00, 0.05, 0.10, 0.20, 0.40, 0.64, 1.00)


def fixed_pairs(axis, initial):
    return torch.cat((axis, initial[:, None, :, None].expand(-1, -1, -1, 20, -1, -1)), dim=1)


def design_matrix(physical, rates):
    r = rates[:, None].double().expand(-1, 20)
    coordinate = torch.arange(1, 21, device=rates.device, dtype=r.dtype)[None].expand_as(r) / 20
    if physical:
        coordinate = coordinate * r / 2
    knots = r.new_tensor(KNOTS)
    segment = torch.searchsorted(knots, coordinate.contiguous()).clamp(1, len(knots) - 1)
    t = (coordinate - knots[segment - 1]) / (knots[segment] - knots[segment - 1])
    hats = torch.zeros(*t.shape, len(knots), device=r.device, dtype=r.dtype)
    hats.scatter_(2, (segment - 1).unsqueeze(-1), (1 - t).unsqueeze(-1))
    hats.scatter_(2, segment.unsqueeze(-1), t.unsqueeze(-1))
    return torch.cat((hats, (r - 1.5).unsqueeze(-1) * hats), dim=-1)


def spline_fit(axis, target, rates, physical):
    """Project source-only sufficient statistics onto a shared piecewise linear time basis."""
    s = axis.permute(0, 3, 1, 2, 4, 5).flatten(3).double()
    y = target.transpose(1, 2).flatten(2).double()
    t = design_matrix(physical, rates)
    gram = s @ s.transpose(-1, -2) / s.shape[-1]
    inner = (s @ y.unsqueeze(-1)).squeeze(-1) / s.shape[-1]
    k = axis.shape[1]
    p = t.shape[-1]
    system = torch.einsum("ntp,ntq,ntij->piqj", t, t, gram).reshape(p * k, p * k)
    rhs = torch.einsum("ntp,nti->pi", t, inner).reshape(-1)
    scale = system.diag().mean()
    eye = torch.eye(p * k, device=axis.device, dtype=system.dtype)
    return torch.linalg.solve(system + 0.02 * scale * eye, rhs).reshape(p, k)


def spline_predict(axis, coef, rates, physical):
    weights = design_matrix(physical, rates) @ coef
    return (axis * weights.transpose(1, 2)[:, :, None, :, None, None].float()).sum(dim=1)


@torch.inference_mode()
def run():
    panels, groups, middle, provenance = sources()
    bank = fields((*panels.values(), middle))
    nested = open_cache()
    OUT.mkdir(exist_ok=True)
    rows, weights = [], []
    for f, held in enumerate(groups):
        _, _, source, panel, legal, ids, scope = fold(panels, held, middle, f)
        item = nested["folds"][f]
        assert item["scope"] == scope and item["train_rows"] == source["rows"][KEYS].to_dict("records")
        assert item["outer_rows"] == legal["rows"][KEYS].to_dict("records")
        d, v, z, u = (item[k].cuda() for k in ("primary_train", "primary_outer", "seed_train", "seed_outer"))
        train, test = pack(source, bank, d, z), pack(legal, bank, v, u)
        a, b = fixed_pairs(train[0], z), fixed_pairs(test[0], u)
        r, s = train[-1].long(), test[-1].long()
        residual = source["y"] - d
        first = fixed_forecast(v, u)[:, :, 0]
        eval_batch = inputs(panel, ids)
        for mode in NAMES:
            if mode == "joint_by_rate_lead":
                coeff = frame_reference.fit(a, residual, r)
                delta = frame_reference.predict(b, coeff, s)
            else:
                physical = mode == "joint_physical_spline"
                coeff = spline_fit(a, residual, r, physical)
                delta = spline_predict(b, coeff, s, physical)
            pred = v + delta
            pred[:, :, 0] = first
            add_rows(rows, eval_batch, [(mode, 0, pred)], scope, 42, f)
            weights.append(dict(scope=scope, fold=f, arm=mode, coeff=coeff.tolist()))
        print(scope, f, "matched source references issued", flush=True)
    q = with_columns(pd.DataFrame(rows))
    assert q.groupby(["scope", "file", "boundary", "rate", "arm"]).lead.nunique().eq(20).all()
    q.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    write(OUT / "weights.json", weights)
    save_receipt(OUT, "receipt.json", code=sha_file(__file__), protocol=sha_file(ROOT / "PROTOCOL.md"),
                 data=provenance, arms=list(NAMES), knots=list(KNOTS), new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    run()
