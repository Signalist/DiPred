"""Separate correction magnitude and directional alignment for the frozen fits."""

import json

import pandas as pd
import torch

from analyze_alignment import paired
from episode_data import Support
from fit_flow_frame import BASE, HERE, SCREEN, STEPS, restore
from fit_material import set_device
from frozen_inputs import load_activity
from kinematics_data import digest
from local_frame import ARMS, forward, prepare
from measured_attention import ID
from phase_directions import dot, field, vectors
from physical_metrics import rows
from projected_phase import short_issues
from revision_data import load_roles
from revision_refs import compare_simple

OUT = HERE / "direction"


def mse_risk(e, d, dims):
    inner = (e*d).mean(dims, keepdim=True)
    energy = d.square().mean(dims, keepdim=True)
    return inner, energy


@torch.inference_mode()
def scores(bank, index, root, weight_info, helper):
    bank["support"] = short_issues(bank["x"], helper)
    metadata = index[[*ID, "shift"]].to_dict("records")
    raw = {}
    for arm, (axes, evidence) in prepare(bank):
        net = restore(root, arm, STEPS[-1], weight_info[arm])
        raw[arm] = vectors(forward(net, arm, axes, evidence)[0])
    center, truth = (bank[k] for k in (BASE, "y"))
    residual = vectors(truth-center)
    dynamic = residual-residual.mean(3, keepdim=True)
    norms = {a: dot(v,v).clamp_min(0).sqrt() for a,v in raw.items()}
    minimum = torch.stack(list(norms.values())).amin(dim=0)
    results, outcomes, matched = [], [], []
    full_dims = (1, 2, 3, 4)
    for arm, d in raw.items():
        rescale = d*(minimum/norms[arm].clamp_min(1e-12))
        matched.append(dot(rescale,rescale))
        alignment, variance = mse_risk(residual, d, full_dims)
        moving = d-d.mean(3, keepdim=True)
        a_mov, v_mov = mse_risk(dynamic, moving, full_dims)
        g = (alignment / variance.clamp_min(1e-20)).clamp(0, 2)
        b = (dot(residual,d)/dot(d,d).clamp_min(1e-20)).clamp(0,2)
        local = torch.where(dot(residual,rescale)<0, -rescale, rescale)
        fields = dict(issued=d, matched_energy=rescale, oracle_scale=g*d, oracle_local_scale=b*d, oracle_matched_sign=local)
        for m, term in fields.items():
            yhat = center + field(term)
            results.extend(dict(r, mode=m) for r in rows(metadata, arm, yhat, truth, center))
        t = torch.cat((alignment.flatten(1), variance.flatten(1), a_mov.flatten(1), v_mov.flatten(1), g.flatten(1)), dim=-1)
        keys = ["inner", "energy", "dynamic_inner", "dynamic_energy", "oracle_window_scale"]
        outcomes.append(pd.concat((index[[*ID, "shift"]].reset_index(drop=True), pd.DataFrame(t.cpu().numpy(), columns=keys)),
                                  axis=1).assign(arm=arm))
    discrepancy = float((torch.stack(matched) - minimum.square()).abs().max())
    assert discrepancy < 1e-6
    results.extend(dict(r, mode="fixed") for r in rows(metadata, BASE, center, truth, center))
    return pd.DataFrame(results), pd.concat(outcomes, ignore_index=True), discrepancy


def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    root = SCREEN / "42"
    run = json.loads((root / "receipt.json").read_text())
    data, labels, active_id = load_activity("development")
    keep = labels.domain.eq("source").to_numpy()
    activity = {k: v[keep] for k, v in data.items()}
    active_index = labels.loc[keep].reset_index(drop=True).assign(panel="activity", shift=-1)
    raw, other_index, archive = load_roles(("source_selection",), ["x", "y", "native", BASE, "empirical", "strong_state_history"])
    compare_simple(raw)
    other_index = other_index.assign(panel="staggered", stratum="all")
    assert set(active_index.file)==set(other_index.file) and len(active_index)==30 and len(other_index)==45
    helper = Support()
    result, decomposition, tolerance = zip(*(scores(bank, labels, root, run["weights"], helper) for bank, labels in
                                           ((activity, active_index), (raw, other_index))))
    table = pd.concat(result, ignore_index=True)
    stats = pd.concat(decomposition, ignore_index=True)
    assert len(table) == 54000
    table.to_csv(OUT/"physical_leads.csv.gz", index=False)
    stats.to_csv(OUT/"direction_windows.csv", index=False)
    comparison = []
    for ident, group in table.groupby(["panel", "stratum"]):
        candidates = group[group.arm.eq("strain_signed") & group["mode"].eq("matched_energy")].assign(choice="strain")
        for arm in [BASE, *ARMS]:
            if arm=="strain_signed":
                continue
            ref = group[group.arm.eq(arm) & group["mode"].eq("fixed" if arm==BASE else "matched_energy")].assign(choice="ref")
            pair = pd.concat((candidates, ref))
            for metric in ("mse", "dynamic", "lag1", "lag4"):
                estimate = paired(pair, metric, "choice", "strain", "ref")
                comparison.append(dict(panel=ident[0], stratum=ident[1], arm="strain_signed", ref=arm,
                                       mode="matched_energy", metric=metric, **estimate))
        for arm in ARMS:
            both = group[group.arm.isin((arm, BASE))]
            for mode in ("issued", "matched_energy", "oracle_scale", "oracle_local_scale", "oracle_matched_sign"):
                current = both[both["mode"].isin((mode, "fixed"))]
                estimate = paired(current, "mse", "mode", mode, "fixed")
                comparison.append(dict(panel=ident[0], stratum=ident[1], arm=arm, ref=BASE, mode=mode, metric="mse", **estimate))
    pd.DataFrame(comparison).to_csv(OUT/"mechanism_paired.csv", index=False)
    lock = dict(code=digest(HERE/"frame_direction.py"), fit_result=digest(root/"receipt.json"),
                observed_activity=active_id, staggered_archive=archive, lead_rows=len(table),
                independent_confirmation_opened=0, max_matched_local_squared_norm_difference=max(tolerance))
    (OUT/"receipt.json").write_text(json.dumps(lock, indent=2)+"\n")
    print("Verified direction and amplitude on", len(table), "actual physical leads", flush=True)


if __name__=="__main__":
    main()
