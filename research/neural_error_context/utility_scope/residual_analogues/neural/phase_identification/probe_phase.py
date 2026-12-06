"""Assess which local time-coordinate corrections are useful at common physical targets."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from fit_material import set_device
from kinematics_data import digest
from measured_overlap import IDENT, place
from phase_directions import adjacent, dot, field, optimal_coefficient, oracle_shift, shift, spatial, vectors
from physical_metrics import rows
from revision_data import load_roles
from revision_refs import compare_simple

HERE = Path(__file__).resolve().parent
OUT = HERE / "probe"
BASE = "simple_refit"
ROLES = ("fit", "source_selection")


def full_window(data, index, center):
    x, y, p = (data[k] for k in ("x", "y", center))
    odd, even = adjacent(x[:, :, -1:], p)
    _, _, time_only = spatial(p, odd)
    e = vectors(y - p)
    q = oracle_shift(e, odd, even)
    odd_q = optimal_coefficient(e, odd)
    even_q = optimal_coefficient(e, even)
    time_q = optimal_coefficient(e, time_only)
    fitted = {
        "fixed": p,
        "best_interpolation": p + field(shift(odd, even, q)),
        "best_clock": p + field(odd_q * odd),
        "best_symmetric": p + field(even_q * even),
        "best_clock_perp_space": p + field(time_q * time_only),
    }
    direct = torch.cat((x[:, :, -1:], p), dim=2)
    q_full = field(q.expand_as(odd))[:, :1]
    clock = torch.arange(1, 21, device=p.device).reshape(1, 1, 20, 1, 1) + q_full
    low = clock.floor().long().clamp(0, 20).expand_as(p)
    alpha = clock - low[:, :1]
    interpolation = direct.gather(2, low) * (1 - alpha) + direct.gather(2, (low + 1).clamp(max=20)) * alpha
    assert torch.allclose(fitted["best_interpolation"], interpolation, rtol=1e-6, atol=8e-8)
    per_lead = []
    for name, forecast in fitted.items():
        per_lead.extend(dict(r, center=center) for r in rows(index, name, forecast, y, p))
    return per_lead, (q, odd, even, odd_q, time_only, time_q)


def consistency(index, data, parameters, center):
    q, odd, even, oq, time_only, tq = parameters
    meta, score = [], []
    count = 0
    for role, group in index.groupby("role"):
        ids = group.pivot(index="file", columns="shift", values="row")
        for offset in (4, 8):
            a, b = (ids[j].to_numpy(dtype=np.int64) for j in (0, offset))
            physical = place(index, ids, a, b, role, offset)
            earlier, later = slice(offset, None), slice(None, 20 - offset)
            assert torch.equal(data["y"][a, :, earlier], data["y"][b, :, later])
            count += len(ids) * (20 - offset)
            truth = vectors(data["y"][b, :, later] - data[center][b, :, later])
            ob, eb = (v[b, :, :, later] for v in (odd, even))
            of, ef = (v[a, :, :, earlier] for v in (odd, even))
            tb = time_only[b, :, :, later]
            qe, ql = q[a, :, :, earlier], q[b, :, :, later]
            oe, te = oq[a, :, :, earlier], tq[a, :, :, earlier]
            options = {
                "fixed": torch.zeros_like(truth),
                "later_oracle": shift(ob, eb, ql),
                "earlier_reusable": shift(ob, eb, qe),
                "earlier_same_vector": shift(of, ef, qe),
                "earlier_sign_flipped": shift(ob, eb, -qe),
                "earlier_displaced": shift(ob, eb, qe.roll(1, dims=2)),
                "earlier_mistimed": shift(ob, eb, qe.roll(5, dims=3)),
                "later_odd_oracle": oq[b, :, :, later] * ob,
                "earlier_odd_reusable": oe * ob,
                "earlier_odd_displaced": oe.roll(1, dims=2) * ob,
                "earlier_odd_mistimed": oe.roll(5, dims=3) * ob,
                "later_perp_oracle": tq[b, :, :, later] * tb,
                "earlier_perp_reusable": te * tb,
            }
            prefix = physical[list(IDENT)].copy().assign(center=center)
            weight = dot(ob, ob)
            a2 = (qe.square() * weight).flatten(1).sum(1)
            b2 = (ql.square() * weight).flatten(1).sum(1)
            cosine = (qe * ql * weight).flatten(1).sum(1) / (a2 * b2).clamp_min(1e-25).sqrt()
            agree = ((qe.sign() == ql.sign()) * weight).flatten(1).sum(1) / weight.flatten(1).sum(1).clamp_min(1e-15)
            meta.append(prefix.assign(weighted_shift_cosine=cosine.cpu().numpy(), sign_agreement=agree.cpu().numpy()))
            before = truth.square().flatten(1).mean(1)
            for label, d in options.items():
                inner = (d * truth).flatten(1).mean(1)
                energy = d.square().flatten(1).mean(1)
                mse = (truth - d).square().flatten(1).mean(1)
                assert torch.allclose(mse, before + energy - 2 * inner, rtol=1e-6, atol=2e-9)
                score.append(prefix.assign(arm=label, mse=mse.cpu().numpy(), dot=inner.cpu().numpy(),
                                           energy=energy.cpu().numpy()))
    assert count == 1288
    return pd.concat(meta, ignore_index=True), pd.concat(score, ignore_index=True)


def summaries(table, keys, filename, competitor):
    out = []
    for values, group in table.groupby(keys):
        for arm in group.arm.unique():
            if arm == competitor:
                continue
            stat = paired(group[group.arm.isin((arm, competitor))], "mse", "arm", arm, competitor)
            out.append(dict(zip(keys, values), arm=arm, reference=competitor, **stat))
    pd.DataFrame(out).to_csv(filename, index=False)


@torch.inference_mode()
def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    data, index, archive = load_roles(ROLES, ["x", "y", "native", BASE, "ordinary_logit"])
    compare_simple(data)
    index = index.assign(row=np.arange(len(index)))
    assert index.groupby("role").file.nunique().to_dict() == {"fit": 31, "source_selection": 15}
    assert set(index.loc[index.role.eq("fit"), "file"]).isdisjoint(index.loc[index.role.eq("source_selection"), "file"])
    all_leads, all_windows, all_transfer = [], [], []
    for center in (BASE, "ordinary_logit"):
        leads, coefficients = full_window(data, index[list(IDENT)].to_dict("records"), center)
        orientation, transfer = consistency(index, data, coefficients, center)
        all_leads.extend(leads)
        all_windows.append(orientation)
        all_transfer.append(transfer)
    score = pd.DataFrame(all_leads)
    assert len(score) == 27600
    score.to_csv(OUT / "physical_leads.csv.gz", index=False)
    summaries(score, ["role", "center"], OUT / "oracle_paired.csv", "fixed")
    pd.concat(all_windows).to_csv(OUT / "same_target_coefficients.csv", index=False)
    transfer = pd.concat(all_transfer, ignore_index=True)
    transfer.to_csv(OUT / "same_target_transfer.csv", index=False)
    summaries(transfer, ["role", "center", "shift"], OUT / "transfer_paired.csv", "fixed")
    receipt = dict(code=digest(Path(__file__)), renderer=digest(HERE / "phase_directions.py"), archive=archive,
                   original_files=46, windows=138, matching_targets_per_center=1288, lead_rows=len(score),
                   native_calls=0, independent_confirmation_opened=0)
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("Scored", len(score), "actual physical leads and", len(transfer), "matched file-shift interventions", flush=True)


if __name__ == "__main__":
    main()
